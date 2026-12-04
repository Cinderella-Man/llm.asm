; ============================================================================
; gp10x_chat_text.asm - the text side of gp10x_chat (LA87): a typed message to the prompt's token ids exactly as Miner
; Llama's server makes them, and the drawn tokens back to text exactly as its stream carries them.
;
;   chat_cli(rdi = argc, rsi = argv) -> rax = CHAT_RUN or CHAT_INPUTS (the program goes on), after the vocabulary is
;       loaded and the message rendered and tokenized; the desk modes (--render, --tokens, --decode, --pieces) and
;       every error end the process here (exit 0, or 2 with a message on stderr). Usage:
;         gp10x_chat <first GGUF shard> [<start state>] "<message>" [--seed N] [--max-tokens N]
;                                                                (the start state is not read: the port makes it, LA86)
;         gp10x_chat <first GGUF shard> --render "<message>"     the prompt, as Miner Llama's server renders it
;         gp10x_chat <first GGUF shard> --tokens "<message>"     its token ids
;         gp10x_chat <first GGUF shard> --inputs <out folder> "<message>" [--seed N] [--reply <id>...]
;         gp10x_chat <first GGUF shard> --decode <id>...         the ids' text, as the server streams it
;         gp10x_chat <first GGUF shard> --pieces                 every token's text and end-of-generation flag
;       "--" ends the options (a message that starts with "--").
;   chat_vocab_open(rdi = path) -> rax = 0, or < 0: any GGUF file whose header holds Flash-Next's tokenizer (the
;       model's first shard, or a copy of its header) mapped read-only; upstream's tokenizer loaded from it; its chat
;       template checked to be Flash-Next's; the end-of-generation ids found as llama.cpp finds them
;   chat_render(rsi = message, rdx = bytes, rdi = out, rcx = capacity) -> rax = the prompt's bytes, or < 0
;   chat_tokenize(rsi = text, rdx = bytes, rdi = int32 out[bytes + 16]) -> rax = ids
;   chat_piece(edi = id) -> rsi = bytes, rdx = length       llama.cpp's token_to_piece, special tokens off
;   chat_is_eog(edi = id) -> eax = 1 if the id ends a generation, else 0
;   chat_out(edi = fd, rsi = bytes, rdx = length), chat_str(edi = fd, rsi = NUL-terminated), chat_u64(edi = fd,
;       rsi = value), chat_hex(edi = fd, rsi = value): writes (decimal, 0x-hex)
;
; The prompt (one user message, Flash-Next's own chat template with the server's inputs: no system message, no tools,
; thinking on, reasoning effort unset, so "xhigh"):
;   <|im_start|>system\n + the template's xhigh reasoning instructions + <|im_end|>\n<|im_start|>user\n + the message
;   with ASCII white space trimmed at both ends (Jinja's trim: C isspace) + <|im_end|>\n<|im_start|>assistant\n<think>\n
; The reasoning instructions are read from the template itself (the GGUF's tokenizer.chat_template), which must be
; Flash-Next's: 8,952 bytes, FNV-1a 64 8b6b0871c5db260b (the release file's and the maker's Swift GSQ-RCO Q2_0 alike).
; A message that is not UTF-8 is refused (the server's JSON parser refuses it), and so is one the template refuses
; (only a tool response: "No user query found in messages.").
; Tokenized whole with upstream's encode_raw: special tokens cut out everywhere, as the server tokenizes a rendered
; prompt (p106/docs/pretokenizer.md). No BOS.
; Back to text as llama.cpp's token_to_piece(special = false): a normal token through the byte map (a code point
; outside it as "[UNK_BYTE_0x..<text>]"), a user-defined token's text as it is, a control, unknown, unused or byte
; token nothing; the end-of-generation ids count as control. End of generation (llama_vocab_is_eog): the FIM pad,
; repo and file-separator tokens (metadata, else by their texts), the tokens with llama.cpp's end-of-turn texts, and
; the eos, eot and eom ids of the metadata.
; References: p106/docs/chat.md; checks p106/tests/chat/check_chat_text.sh.
; upstream's tokenizer (host_tokenizer.asm) is included unchanged; shared/tokenizer.asm is linked. No libc.
; ============================================================================
bits 64
default rel

%define CHAT_RUN        0
%define CHAT_INPUTS     5
%define MSG_CAP         131072                  ; a message's bytes (an argument's limit on Linux)
%define PROMPT_CAP      (MSG_CAP + 4096)
%define IDS_CAP         (PROMPT_CAP + 16)
%define TPL_LEN         8952                    ; Flash-Next's chat template
%define TPL_FNV         0x8b6b0871c5db260b
%define TPL_RI_OFF      2471                    ; its xhigh reasoning instructions
%define TPL_RI_LEN      207
%define MAX_EOG         32
%define MAX_REPLY_IDS   4096
%define PIECE_CAP       65536

%include "host_tokenizer.asm"

global chat_cli, chat_vocab_open, chat_render, chat_tokenize, chat_piece, chat_is_eog, chat_out, chat_str, chat_u64
global chat_hex
global chat_shard1, chat_shard3, chat_state, chat_outdir, chat_seed, chat_max, chat_ids, chat_n_ids
global chat_reply_ids, chat_n_reply, chat_n_eog, chat_eog
global sys_write_all, str_len, pretok_next

section .rodata
k_tpl:      db 'tokenizer.chat_template', 0
k_eos:      db 'tokenizer.ggml.eos_token_id', 0
k_eot:      db 'tokenizer.ggml.eot_token_id', 0
k_eom:      db 'tokenizer.ggml.eom_token_id', 0
k_fim_pad:  db 'tokenizer.ggml.fim_pad_token_id', 0
k_fim_rep:  db 'tokenizer.ggml.fim_rep_token_id', 0
k_fim_sep:  db 'tokenizer.ggml.fim_sep_token_id', 0
p_sys:      db '<|im_start|>system', 10
p_sys_len   equ $ - p_sys
p_user:     db '<|im_end|>', 10, '<|im_start|>user', 10
p_user_len  equ $ - p_user
p_gen:      db '<|im_end|>', 10, '<|im_start|>assistant', 10, '<think>', 10
p_gen_len   equ $ - p_gen
tr_open:    db '<tool_response>'
tr_open_len equ $ - tr_open
tr_close:   db '</tool_response>'
tr_close_len equ $ - tr_close
unk_open:   db '[UNK_BYTE_0x'
hexd:       db '0123456789abcdef'
; llama.cpp's texts (src/llama-vocab.cpp, load): a byte count, then the text; a zero count ends a list
fim_pad_t:  db 11, '<|fim_pad|>', 9, '<fim-pad>', 9, '<fim_pad>', 5, '<PAD>', 5, '[PAD]', 0
fim_rep_t:  db 12, '<|fim_repo|>', 13, '<|repo_name|>', 10, '<fim-repo>', 6, '<REPO>', 10, '<reponame>', 0
fim_sep_t:  db 12, '<|file_sep|>', 24, '<|plamo:file_separator|>', 0
eog_t:      db 10, '<|eot_id|>', 7, '<|eot|>', 10, '<|im_end|>', 7, '<|end|>', 10, '<|return|>', 8, '<|call|>'
            db 9, '<|flush|>', 9, '<|calls|>', 13, '<end_of_turn>', 13, '<|endoftext|>', 4, '</s>', 10, '<|eom_id|>'
            db 5, '<EOT>', 6, '_<EOT>', 5, '[EOT]', 5, '[EOS]', 15, '<|end_of_text|>', 18, '<end_of_utterance>'
            db 5, '<eos>', 7, '<turn|>', 16, '<|tool_response>'
            db 27, 0xef, 0xbd, 0x9c, 'end', 0xe2, 0x96, 0x81, 'of', 0xe2, 0x96, 0x81, 'sentence', 0xef, 0xbd, 0x9c, '>'
            db 4, '[e~[', 15, '<|ifm|im_end|>', 0
; messages
s_usage:    db 'usage: gp10x_chat <first GGUF shard> "<message>" [--seed N] [--max-tokens N]', 10
            db '       gp10x_chat <first GGUF shard> --render | --tokens "<message>"', 10
            db '       gp10x_chat <first GGUF shard> --inputs <out folder> "<message>" [--seed N] [--reply <id>...]', 10
            db '       gp10x_chat <first GGUF shard> --decode <id>... | --pieces', 10, 0
s_open:     db 'gp10x_chat: cannot read a GGUF header from ', 0
s_tpl:      db 'gp10x_chat: the chat template is not Flash-Next', 39, 's (8,952 bytes, FNV-1a 8b6b0871c5db260b); the port renders only that one', 10, 0
s_utf8:     db 'gp10x_chat: the message is not UTF-8 (Miner Llama', 39, 's server refuses such a request)', 10, 0
s_long:     db 'gp10x_chat: the message is longer than 131,072 bytes', 10, 0
s_toolonly: db 'gp10x_chat: the template refuses a message that is only a tool response ("No user query found in messages.")', 10, 0
s_num:      db 'gp10x_chat: not a number: ', 0
s_id:       db 'gp10x_chat: not a token id of the vocabulary: ', 0
s_seedmax:  db 'gp10x_chat: seed 4294967295 means a random seed to Miner Llama; give another', 10, 0
s_noshard3: db 'gp10x_chat: the first shard', 39, 's name has no "-00001-of-" (the third shard is named from it)', 10, 0
s_nl:       db 10, 0
s_sp:       db ' ', 0
o_seed:     db '--seed', 0
o_max:      db '--max-tokens', 0
o_render:   db '--render', 0
o_tokens:   db '--tokens', 0
o_decode:   db '--decode', 0
o_pieces:   db '--pieces', 0
o_inputs:   db '--inputs', 0
o_reply:    db '--reply', 0
o_end:      db '--', 0
shard_one:  db '-00001-of-'

section .data
align 8
vocab:      dq 0                                ; tokenizer_init: no vocabulary size required
chat_seed:  dq 42                               ; the request's sampling seed (census r15: 42)
chat_max:   dq 0                                ; the reply's tokens at most (0: until the end of generation)

section .bss
alignb 8
chat_shard1:    resq 1
chat_state:     resq 1
chat_outdir:    resq 1
chat_n_ids:     resq 1
chat_n_reply:   resq 1
chat_n_eog:     resq 1
chat_eog:       resd MAX_EOG
chat_reply_ids: resd MAX_REPLY_IDS
chat_shard3:    resb 4096
ct_base:        resq 1
ct_end:         resq 1
ct_mode:        resq 1
ct_msg:         resq 1
ct_tpl:         resq 1                          ; the template's bytes
ct_rsp:         resq 1
ct_wbuf:        resb 32
ct_inmap:       resb 512                        ; the byte map: code point -> 1 if it stands for a byte
ct_byte:        resb 512                        ; and which
alignb 16
ct_prompt:      resb PROMPT_CAP
alignb 16
chat_ids:       resd IDS_CAP
ct_piece:       resb PIECE_CAP + 64

section .text

; ---- what shared/tokenizer.asm and host_tokenizer.asm need
fatal:                                          ; rdi = message (host_tokenizer's bad vocabulary)
    mov     rsi, rdi
    mov     edi, 2
    call    chat_str
    mov     edi, 2
    mov     eax, 60
    syscall
sys_write_all:                                  ; rdi = fd, rsi = bytes, rdx = length (tok_write_stdout, unused)
    jmp     chat_out
str_len:                                        ; rdi = string -> rax (tok_build_chat_prompt, unused)
    xor     eax, eax
.l: cmp     byte [rdi + rax], 0
    je      .d
    inc     rax
    jmp     .l
.d: ret
pretok_next:                                    ; (tok_encode_bpe with --pretok, never set here)
    mov     rax, rsi
    ret

; ---- writes
; chat_out(edi = fd, rsi = bytes, rdx = length)
chat_out:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
.w: test    r13, r13
    jz      .done
    mov     eax, 1
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, r13
    syscall
    cmp     rax, -4                             ; EINTR
    je      .w
    test    rax, rax
    jle     .done
    add     r12, rax
    sub     r13, rax
    jmp     .w
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; chat_str(edi = fd, rsi = NUL-terminated)
chat_str:
    push    rdi
    push    rsi
    mov     rdi, rsi
    call    str_len
    mov     rdx, rax
    pop     rsi
    pop     rdi
    jmp     chat_out

; chat_u64(edi = fd, rsi = value), in decimal
chat_u64:
    push    rbx
    mov     ebx, edi
    mov     rax, rsi
    lea     rsi, [ct_wbuf + 31]
    mov     ecx, 10
.d: xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     rsi
    mov     [rsi], dl
    test    rax, rax
    jnz     .d
    lea     rdx, [ct_wbuf + 31]
    sub     rdx, rsi
    mov     edi, ebx
    pop     rbx
    jmp     chat_out

; chat_hex(edi = fd, rsi = value), as 0x and 16 hex digits
chat_hex:
    mov     dword [ct_wbuf], '0x'
    lea     r8, [hexd]
    mov     ecx, 15
.h: mov     rax, rsi
    and     eax, 15
    mov     al, [r8 + rax]
    mov     [ct_wbuf + 2 + rcx], al
    shr     rsi, 4
    dec     ecx
    jns     .h
    lea     rsi, [ct_wbuf]
    mov     edx, 18
    jmp     chat_out

; ct_die(rsi = message, rdi = a second string or 0): to stderr, exit 2
ct_die:
    push    rdi
    mov     edi, 2
    call    chat_str
    pop     rsi
    test    rsi, rsi
    jz      .x
    mov     edi, 2
    call    chat_str
    mov     edi, 2
    lea     rsi, [s_nl]
    call    chat_str
.x: mov     edi, 2
    mov     eax, 60
    syscall

; ---- the GGUF header
; ct_skip(rax = a value's type field) -> rsi = the byte after the value, or 0 past the mapping
ct_skip:
    mov     ecx, [rax]
    lea     rsi, [rax + 4]
    cmp     ecx, 12
    ja      .bad
    cmp     ecx, 8
    je      .str
    cmp     ecx, 9
    je      .arr
    call    ct_size
    add     rsi, rdx
    jmp     .chk
.str:
    lea     rdx, [rsi + 8]
    cmp     rdx, [ct_end]
    ja      .bad
    mov     rdx, [rsi]
    cmp     rdx, [ct_end]
    ja      .bad
    lea     rsi, [rsi + rdx + 8]
    jmp     .chk
.arr:
    lea     rdx, [rsi + 12]
    cmp     rdx, [ct_end]
    ja      .bad
    mov     ecx, [rsi]                          ; element type
    mov     r8, [rsi + 4]                       ; count
    add     rsi, 12
    cmp     ecx, 8
    jne     .fixed
.sl:
    test    r8, r8
    jz      .chk
    lea     rdx, [rsi + 8]
    cmp     rdx, [ct_end]
    ja      .bad
    mov     rdx, [rsi]
    cmp     rdx, [ct_end]
    ja      .bad
    lea     rsi, [rsi + rdx + 8]
    cmp     rsi, [ct_end]
    ja      .bad
    dec     r8
    jmp     .sl
.fixed:
    cmp     ecx, 12
    ja      .bad
    cmp     ecx, 9
    je      .bad                                ; (arrays of arrays: not in a tokenizer's header)
    call    ct_size
    cmp     r8, [ct_end]
    ja      .bad
    imul    rdx, r8
    add     rsi, rdx
.chk:
    cmp     rsi, [ct_end]
    jbe     .ok
.bad:
    xor     esi, esi
.ok:
    ret
; ecx = scalar type -> rdx = its bytes
ct_size:
    mov     edx, 1
    cmp     ecx, 1
    jbe     .d
    cmp     ecx, 7
    je      .d
    mov     edx, 2
    cmp     ecx, 3
    jbe     .d
    mov     edx, 4
    cmp     ecx, 6
    jbe     .d
    mov     edx, 8
.d: ret

; gg_meta(rdi = key, NUL-terminated) -> rax = the value's type field, or 0 (host_tokenizer's interface)
gg_meta:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    call    str_len
    mov     r13, rax
    mov     rbx, [ct_base]
    mov     r14, [rbx + 16]                     ; key-value count
    lea     rsi, [rbx + 24]
.kv:
    test    r14, r14
    jz      .absent
    lea     rax, [rsi + 8]
    cmp     rax, [ct_end]
    ja      .absent
    mov     rdx, [rsi]
    cmp     rdx, 65536
    ja      .absent
    lea     rdi, [rsi + 8]
    lea     rax, [rdi + rdx]                    ; the value's type field
    lea     rcx, [rax + 4]
    cmp     rcx, [ct_end]
    ja      .absent
    cmp     rdx, r13
    jne     .skip
    xor     ecx, ecx
.cmp:
    cmp     rcx, r13
    jae     .found
    mov     r8b, [rdi + rcx]
    cmp     r8b, [r12 + rcx]
    jne     .skip
    inc     rcx
    jmp     .cmp
.skip:
    call    ct_skip
    test    rsi, rsi
    jz      .absent
    dec     r14
    jmp     .kv
.absent:
    xor     eax, eax
.found:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ct_meta_id(rdi = key) -> rax = the u32/i32 value, or -1 when absent
ct_meta_id:
    call    gg_meta
    test    rax, rax
    jz      .none
    mov     ecx, [rax]
    cmp     ecx, 4
    je      .u32
    cmp     ecx, 5
    je      .u32
    cmp     ecx, 10
    je      .u64
    cmp     ecx, 11
    je      .u64
.none:
    mov     rax, -1
    ret
.u32:
    mov     eax, [rax + 4]
    ret
.u64:
    mov     rax, [rax + 4]
    ret

; ct_text_id(rsi = text, rdx = bytes) -> rax = the token with that text, or -1 (llama.cpp's token_to_id)
ct_text_id:
    push    rbx
    call    vslot
    pop     rbx
    mov     eax, edx
    test    eax, eax
    jz      .none
    dec     eax
    ret
.none:
    mov     rax, -1
    ret

; ct_eog_add(eax = id; -1 ignored): into the end-of-generation set, once
ct_eog_add:
    cmp     eax, -1
    je      .r
    test    eax, eax
    js      .r
    cmp     rax, [vsize]
    jae     .r
    mov     rcx, [chat_n_eog]
    xor     edx, edx
.l: cmp     rdx, rcx
    jae     .add
    lea     r8, [chat_eog]
    cmp     [r8 + rdx * 4], eax
    je      .r
    inc     rdx
    jmp     .l
.add:
    cmp     rcx, MAX_EOG
    jae     .r
    lea     r8, [chat_eog]
    mov     [r8 + rcx * 4], eax
    inc     qword [chat_n_eog]
.r: ret

; ct_list_first(rbx = a list of counted texts) -> rax = the first text's token, or -1
ct_list_first:
.l: movzx   edx, byte [rbx]
    test    edx, edx
    jz      .none
    lea     rsi, [rbx + 1]
    lea     rbx, [rbx + rdx + 1]
    push    rbx
    call    ct_text_id
    pop     rbx
    cmp     rax, -1
    je      .l
    ret
.none:
    mov     rax, -1
    ret

; ct_fim(rdi = metadata key, rbx = its texts): the id from the metadata, else the first text found, into the set
ct_fim:
    call    ct_meta_id
    cmp     rax, -1
    jne     .add
    call    ct_list_first
.add:
    jmp     ct_eog_add

; chat_vocab_open(rdi = path) -> rax = 0; -1 cannot map, -2 not a GGUF header, -3 not Flash-Next's template
chat_vocab_open:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 152                            ; struct stat
    mov     eax, 2                              ; open(path, O_RDONLY)
    xor     esi, esi
    xor     edx, edx
    syscall
    test    rax, rax
    js      .nomap
    mov     ebx, eax
    mov     eax, 5                              ; fstat
    mov     edi, ebx
    mov     rsi, rsp
    syscall
    test    rax, rax
    js      .nomap
    mov     r12, [rsp + 48]                     ; st_size
    cmp     r12, 64
    jb      .nomap
    mov     eax, 9                              ; mmap(0, size, PROT_READ, MAP_PRIVATE, fd, 0)
    xor     edi, edi
    mov     rsi, r12
    mov     edx, 1
    mov     r10d, 2
    mov     r8d, ebx
    xor     r9d, r9d
    syscall
    cmp     rax, -4096
    ja      .nomap
    mov     [ct_base], rax
    add     r12, rax
    mov     [ct_end], r12
    mov     eax, 3                              ; close (the mapping stays)
    mov     edi, ebx
    syscall
    mov     rbx, [ct_base]
    cmp     dword [rbx], 'GGUF'
    jne     .notgguf
    cmp     dword [rbx + 4], 3
    jne     .notgguf
    mov     r14, [rbx + 16]                     ; every key and value inside the mapping
    cmp     r14, 65536
    ja      .notgguf
    lea     rsi, [rbx + 24]
.walk:
    test    r14, r14
    jz      .walked
    lea     rax, [rsi + 8]
    cmp     rax, [ct_end]
    ja      .notgguf
    mov     rdx, [rsi]
    cmp     rdx, 65536
    ja      .notgguf
    lea     rax, [rsi + rdx + 8]
    lea     rcx, [rax + 4]
    cmp     rcx, [ct_end]
    ja      .notgguf
    call    ct_skip
    test    rsi, rsi
    jz      .notgguf
    dec     r14
    jmp     .walk
.walked:
    lea     rdi, [k_tpl]                        ; the chat template: Flash-Next's
    call    gg_meta
    test    rax, rax
    jz      .tpl_bad
    cmp     dword [rax], 8
    jne     .tpl_bad
    cmp     qword [rax + 4], TPL_LEN
    jne     .tpl_bad
    lea     rsi, [rax + 12]
    mov     [ct_tpl], rsi
    mov     rax, 0xcbf29ce484222325
    mov     r8, 0x100000001b3
    xor     ecx, ecx
.fnv:
    movzx   edx, byte [rsi + rcx]
    xor     rax, rdx
    imul    rax, r8
    inc     ecx
    cmp     ecx, TPL_LEN
    jb      .fnv
    mov     rcx, TPL_FNV
    cmp     rax, rcx
    jne     .tpl_bad
    mov     [ct_rsp], rsp
    and     rsp, -16
    call    tokenizer_init                      ; upstream's: tokens, merges, types (exits on a bad vocabulary)
    mov     rsp, [ct_rsp]
    xor     ebx, ebx                            ; the byte map, as tokenizer_init builds reverse_bytes
    mov     r12d, 256
.bm:
    mov     eax, ebx
    cmp     eax, 33
    jb      .remap
    cmp     eax, 126
    jbe     .byte
    cmp     eax, 161
    jb      .remap
    cmp     eax, 172
    jbe     .byte
    cmp     eax, 174
    jae     .byte
.remap:
    mov     eax, r12d
    inc     r12d
.byte:
    lea     rcx, [ct_inmap]
    mov     byte [rcx + rax], 1
    lea     rcx, [ct_byte]
    mov     [rcx + rax], bl
    inc     ebx
    cmp     ebx, 256
    jb      .bm
    mov     qword [chat_n_eog], 0               ; end of generation, as llama.cpp's vocabulary load
    lea     rdi, [k_fim_pad]
    lea     rbx, [fim_pad_t]
    call    ct_fim
    lea     rdi, [k_fim_rep]
    lea     rbx, [fim_rep_t]
    call    ct_fim
    lea     rdi, [k_fim_sep]
    lea     rbx, [fim_sep_t]
    call    ct_fim
    lea     rbx, [eog_t]
.eogt:
    movzx   edx, byte [rbx]
    test    edx, edx
    jz      .eogt_done
    lea     rsi, [rbx + 1]
    lea     rbx, [rbx + rdx + 1]
    push    rbx
    call    ct_text_id
    pop     rbx
    call    ct_eog_add
    jmp     .eogt
.eogt_done:
    lea     rdi, [k_eos]
    call    ct_meta_id
    call    ct_eog_add
    lea     rdi, [k_eot]
    call    ct_meta_id
    call    ct_eog_add
    lea     rdi, [k_eom]
    call    ct_meta_id
    call    ct_eog_add
    xor     eax, eax
    jmp     .ret
.nomap:
    mov     rax, -1
    jmp     .ret
.notgguf:
    mov     rax, -2
    jmp     .ret
.tpl_bad:
    mov     rax, -3
.ret:
    add     rsp, 152
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ---- the prompt
; ct_utf8_ok(rsi = bytes, rdx = length) -> eax = 0 if well-formed UTF-8 (RFC 3629, as a JSON parser takes it), else 1
ct_utf8_ok:
    add     rdx, rsi
.l: cmp     rsi, rdx
    jae     .ok
    movzx   eax, byte [rsi]
    inc     rsi
    cmp     eax, 0x80
    jb      .l
    cmp     eax, 0xc2
    jb      .bad
    cmp     eax, 0xdf
    jbe     .one
    mov     ecx, 0x80                           ; the second byte's range
    mov     r8d, 0xbf
    cmp     eax, 0xe0
    jne     .e1
    mov     ecx, 0xa0
    jmp     .two
.e1:
    cmp     eax, 0xed
    jne     .e2
    mov     r8d, 0x9f
    jmp     .two
.e2:
    cmp     eax, 0xef
    jbe     .two
    cmp     eax, 0xf0
    jne     .f1
    mov     ecx, 0x90
    jmp     .three
.f1:
    cmp     eax, 0xf4
    ja      .bad
    jb      .three
    mov     r8d, 0x8f
.three:                                         ; 4-byte: the second byte in [ecx, r8d], then two continuations
    cmp     rsi, rdx
    jae     .bad
    movzx   r9d, byte [rsi]
    cmp     r9d, ecx
    jb      .bad
    cmp     r9d, r8d
    ja      .bad
    inc     rsi
    jmp     .cont2
.two:                                           ; 3-byte: the second byte in [ecx, r8d], then one continuation
    cmp     rsi, rdx
    jae     .bad
    movzx   r9d, byte [rsi]
    cmp     r9d, ecx
    jb      .bad
    cmp     r9d, r8d
    ja      .bad
    inc     rsi
    jmp     .one
.cont2:
    cmp     rsi, rdx
    jae     .bad
    movzx   r9d, byte [rsi]
    and     r9d, 0xc0
    cmp     r9d, 0x80
    jne     .bad
    inc     rsi
.one:
    cmp     rsi, rdx
    jae     .bad
    movzx   r9d, byte [rsi]
    and     r9d, 0xc0
    cmp     r9d, 0x80
    jne     .bad
    inc     rsi
    jmp     .l
.ok:
    xor     eax, eax
    ret
.bad:
    mov     eax, 1
    ret

; ct_space(al = byte) -> ZF set if C isspace: ' ', \t, \n, \v, \f, \r
ct_space:
    cmp     al, ' '
    je      .r
    cmp     al, 9
    jb      .no
    cmp     al, 13
    ja      .no
    cmp     al, al
.r: ret
.no:
    push    rax
    mov     eax, 1
    test    eax, eax                            ; ZF clear
    pop     rax
    ret

; ct_copy(rsi = bytes, rcx = length) to [rdi], rdi advanced
ct_copy:
    rep     movsb
    ret

; chat_render(rsi = message, rdx = bytes, rdi = out, rcx = capacity) -> rax = the prompt's bytes; -1 not UTF-8,
; -2 too long, -3 the template refuses it (a tool response only)
chat_render:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rdi
    mov     r15, rcx
    cmp     r13, MSG_CAP
    ja      .long
    call    ct_utf8_ok
    test    eax, eax
    jnz     .notutf8
.lstrip:                                        ; trim
    test    r13, r13
    jz      .stripped
    mov     al, [r12]
    call    ct_space
    jne     .rstrip
    inc     r12
    dec     r13
    jmp     .lstrip
.rstrip:
    mov     al, [r12 + r13 - 1]
    call    ct_space
    jne     .stripped
    dec     r13
    jnz     .rstrip
.stripped:
    cmp     r13, tr_close_len                   ; content.startswith('<tool_response>') and
    jb      .render                             ; content.endswith('</tool_response>'): no user query
    mov     rsi, r12
    lea     rdi, [tr_open]
    mov     ecx, tr_open_len
    repe    cmpsb
    jne     .render
    lea     rsi, [r12 + r13 - tr_close_len]
    lea     rdi, [tr_close]
    mov     ecx, tr_close_len
    repe    cmpsb
    je      .toolonly
.render:
    lea     rax, [r13 + p_sys_len + TPL_RI_LEN + p_user_len + p_gen_len]
    cmp     rax, r15
    ja      .long
    mov     rbx, rax
    mov     rdi, r14
    lea     rsi, [p_sys]
    mov     ecx, p_sys_len
    call    ct_copy
    mov     rsi, [ct_tpl]
    add     rsi, TPL_RI_OFF
    mov     ecx, TPL_RI_LEN
    call    ct_copy
    lea     rsi, [p_user]
    mov     ecx, p_user_len
    call    ct_copy
    mov     rsi, r12
    mov     rcx, r13
    call    ct_copy
    lea     rsi, [p_gen]
    mov     ecx, p_gen_len
    call    ct_copy
    mov     rax, rbx
    jmp     .ret
.notutf8:
    mov     rax, -1
    jmp     .ret
.long:
    mov     rax, -2
    jmp     .ret
.toolonly:
    mov     rax, -3
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; chat_tokenize(rsi = text, rdx = bytes, rdi = int32 out) -> rax = ids (upstream's encode_raw)
chat_tokenize:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    push    rdi
    sub     rsp, 8
    call    encode_raw                          ; -> rdi = past the last id
    add     rsp, 8
    pop     rax
    sub     rdi, rax
    shr     rdi, 2
    mov     rax, rdi
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ---- back to text
; chat_is_eog(edi = id) -> eax
chat_is_eog:
    mov     rcx, [chat_n_eog]
    xor     edx, edx
    lea     r8, [chat_eog]
.l: cmp     rdx, rcx
    jae     .no
    cmp     [r8 + rdx * 4], edi
    je      .yes
    inc     rdx
    jmp     .l
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; chat_piece(edi = id) -> rsi = bytes, rdx = length
chat_piece:
    push    rbx
    push    r12
    push    r13
    push    r14
    lea     r14, [ct_piece]                     ; the out cursor
    mov     r12d, edi
    cmp     r12, [vsize]
    jae     .done
    call    chat_is_eog                         ; (llama.cpp makes them control)
    test    eax, eax
    jnz     .done
    mov     rax, [token_types]
    mov     eax, [rax + r12 * 4]
    cmp     eax, 4
    je      .user
    cmp     eax, 1
    jne     .done                               ; control, unknown, unused, byte: nothing
    mov     rax, [vstrings + r12 * 8]           ; a normal token: its text through the byte map
    lea     rsi, [rax + 8]
    mov     rdx, [rax]
    add     rdx, rsi
    mov     r13, rsi                            ; the text, for an [UNK_BYTE_..] piece
.cp:
    cmp     rsi, rdx
    jae     .done
    mov     rbx, rsi                            ; the code point's bytes start here
    call    utf8
    cmp     eax, 512
    jae     .unk
    lea     rcx, [ct_inmap]
    cmp     byte [rcx + rax], 0
    je      .unk
    lea     rcx, [ct_byte]
    mov     al, [rcx + rax]
    lea     rcx, [ct_piece + PIECE_CAP]
    cmp     r14, rcx
    jae     .cp
    mov     [r14], al
    inc     r14
    jmp     .cp
.unk:                                           ; "[UNK_BYTE_0x" + the code point's bytes in hex + the text + "]"
    push    rsi
    push    rdx
    lea     rax, [ct_piece + PIECE_CAP - 64]
    mov     rcx, rdx                            ; (rdx: the text's end)
    sub     rcx, r13                            ; the text's bytes
    lea     r8, [r14 + rcx + 32]
    cmp     r8, rax
    ja      .unk_skip
    mov     rdi, r14
    push    rsi
    lea     rsi, [unk_open]
    mov     ecx, 12
    rep     movsb
    pop     rsi
    lea     r9, [hexd]
.hex:
    cmp     rbx, rsi
    jae     .hex_done
    movzx   eax, byte [rbx]
    mov     ecx, eax
    shr     ecx, 4
    mov     cl, [r9 + rcx]
    mov     [rdi], cl
    and     eax, 15
    mov     al, [r9 + rax]
    mov     [rdi + 1], al
    add     rdi, 2
    inc     rbx
    jmp     .hex
.hex_done:
    mov     rsi, r13
    mov     rcx, [rsp]                          ; the text's end
    sub     rcx, r13
    rep     movsb
    mov     byte [rdi], ']'
    inc     rdi
    mov     r14, rdi
.unk_skip:
    pop     rdx
    pop     rsi
    jmp     .cp
.user:
    mov     rax, [vstrings + r12 * 8]           ; a user-defined token: its text as it is
    lea     rsi, [rax + 8]
    mov     rcx, [rax]
    cmp     rcx, PIECE_CAP
    ja      .done
    mov     rdi, r14
    rep     movsb
    mov     r14, rdi
.done:
    lea     rsi, [ct_piece]
    mov     rdx, r14
    sub     rdx, rsi
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---- the command line
; ct_streq(rdi, rsi: NUL-terminated) -> ZF set when equal
ct_streq:
.l: mov     al, [rdi]
    cmp     al, [rsi]
    jne     .r
    test    al, al
    jz      .r
    inc     rdi
    inc     rsi
    jmp     .l
.r: ret

; ct_number(rsi = NUL-terminated decimal) -> rax, or dies
ct_number:
    xor     eax, eax
    mov     rdi, rsi
    cmp     byte [rdi], 0
    je      .bad
.l: movzx   ecx, byte [rdi]
    test    ecx, ecx
    jz      .r
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .bad
    mov     rdx, 0x0ccccccccccccccc             ; no overflow
    cmp     rax, rdx
    ja      .bad
    imul    rax, rax, 10
    add     rax, rcx
    inc     rdi
    jmp     .l
.r: ret
.bad:
    mov     rdi, rsi
    lea     rsi, [s_num]
    jmp     ct_die

; ct_id(rsi = NUL-terminated) -> eax = a token id of the vocabulary, or dies
ct_id:
    push    rsi
    call    ct_number
    pop     rsi
    cmp     rax, [vsize]
    jb      .ok
    mov     rdi, rsi
    lea     rsi, [s_id]
    jmp     ct_die
.ok:
    ret

; chat_cli(rdi = argc, rsi = argv) -> rax = CHAT_RUN or CHAT_INPUTS
chat_cli:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                            ; argc
    mov     r13, rsi                            ; argv
    cmp     r12, 3
    jb      .usage
    mov     rax, [r13 + 8]
    mov     [chat_shard1], rax
    mov     qword [ct_mode], CHAT_RUN
    xor     r15d, r15d                          ; positionals: r15 of them, in pos[]
    sub     rsp, 32                             ; [0], [8]: the positionals; [16]: --reply's first id; [24]: --decode's
    mov     qword [rsp + 16], 0
    mov     qword [rsp + 24], 0
    mov     ebx, 2                              ; argv index
    xor     ebp, ebp                            ; 1 after "--"
.arg:
    cmp     rbx, r12
    jae     .args_done
    mov     r14, [r13 + rbx * 8]
    inc     ebx
    test    ebp, ebp
    jnz     .positional
    mov     rdi, r14
    lea     rsi, [o_end]
    call    ct_streq
    jne     .a1
    mov     ebp, 1
    jmp     .arg
.a1:
    mov     rdi, r14
    lea     rsi, [o_seed]
    call    ct_streq
    jne     .a2
    cmp     rbx, r12
    jae     .usage
    mov     rsi, [r13 + rbx * 8]
    inc     ebx
    call    ct_number
    mov     ecx, 0xffffffff
    cmp     rax, rcx
    ja      .usage
    je      .seedmax
    mov     [chat_seed], rax
    jmp     .arg
.a2:
    mov     rdi, r14
    lea     rsi, [o_max]
    call    ct_streq
    jne     .a3
    cmp     rbx, r12
    jae     .usage
    mov     rsi, [r13 + rbx * 8]
    inc     ebx
    call    ct_number
    test    rax, rax
    jz      .usage
    mov     [chat_max], rax
    jmp     .arg
.a3:
    mov     rdi, r14
    lea     rsi, [o_render]
    call    ct_streq
    jne     .a4
    mov     qword [ct_mode], 1
    jmp     .arg
.a4:
    mov     rdi, r14
    lea     rsi, [o_tokens]
    call    ct_streq
    jne     .a5
    mov     qword [ct_mode], 2
    jmp     .arg
.a5:
    mov     rdi, r14
    lea     rsi, [o_decode]
    call    ct_streq
    jne     .a6
    mov     qword [ct_mode], 3
    mov     [rsp + 24], rbx                     ; the ids from here on
    jmp     .args_done
.a6:
    mov     rdi, r14
    lea     rsi, [o_pieces]
    call    ct_streq
    jne     .a7
    mov     qword [ct_mode], 4
    jmp     .arg
.a7:
    mov     rdi, r14
    lea     rsi, [o_inputs]
    call    ct_streq
    jne     .a8
    cmp     rbx, r12
    jae     .usage
    mov     qword [ct_mode], CHAT_INPUTS
    mov     rax, [r13 + rbx * 8]
    mov     [chat_outdir], rax
    inc     ebx
    jmp     .arg
.a8:
    mov     rdi, r14
    lea     rsi, [o_reply]
    call    ct_streq
    jne     .positional
    mov     [rsp + 16], rbx                     ; the reply's ids: every argument after it
    mov     rbx, r12
    jmp     .arg
.positional:
    cmp     r15, 2
    jae     .usage
    mov     [rsp + r15 * 8], r14
    inc     r15
    jmp     .arg
.args_done:
    mov     rdi, [chat_shard1]                  ; the vocabulary, the template
    call    chat_vocab_open
    test    rax, rax
    jz      .opened
    cmp     rax, -3
    je      .tpl_bad
    lea     rsi, [s_open]
    mov     rdi, [chat_shard1]
    call    ct_die
.tpl_bad:
    lea     rsi, [s_tpl]
    xor     edi, edi
    call    ct_die
.opened:
    mov     rax, [ct_mode]
    cmp     rax, 3
    je      .decode
    cmp     rax, 4
    je      .pieces
    mov     rcx, 1                              ; the message: the last positional (run mode: the message, or a
    test    rax, rax                            ; start state and the message: LA87 reads no start state since
    jnz     .one                                ; LA86, LA94's resume puts its state file there)
    cmp     r15, 1
    je      .one
    mov     rcx, 2
.one:
    cmp     r15, rcx
    jne     .usage
    mov     rax, [rsp + r15 * 8 - 8]
    mov     [ct_msg], rax
    cmp     r15, 2
    jne     .render
    mov     rax, [rsp]
    mov     [chat_state], rax
.render:
    mov     rdi, [ct_msg]
    call    str_len
    mov     rdx, rax
    mov     rsi, [ct_msg]
    lea     rdi, [ct_prompt]
    mov     ecx, PROMPT_CAP
    call    chat_render
    test    rax, rax
    jns     .rendered
    lea     rsi, [s_utf8]
    cmp     rax, -1
    je      .die0
    lea     rsi, [s_long]
    cmp     rax, -2
    je      .die0
    lea     rsi, [s_toolonly]
.die0:
    xor     edi, edi
    call    ct_die
.rendered:
    mov     r14, rax                            ; the prompt's bytes
    cmp     qword [ct_mode], 1
    jne     .tokenize
    mov     edi, 1
    lea     rsi, [ct_prompt]
    mov     rdx, r14
    call    chat_out
    jmp     .exit0
.tokenize:
    lea     rsi, [ct_prompt]
    mov     rdx, r14
    lea     rdi, [chat_ids]
    call    chat_tokenize
    mov     [chat_n_ids], rax
    cmp     qword [ct_mode], 2
    jne     .program
    xor     ebx, ebx
.tl:
    cmp     rbx, [chat_n_ids]
    jae     .tl_done
    test    rbx, rbx
    jz      .tl_n
    mov     edi, 1
    lea     rsi, [s_sp]
    call    chat_str
.tl_n:
    lea     rax, [chat_ids]
    mov     esi, [rax + rbx * 4]
    mov     edi, 1
    call    chat_u64
    inc     rbx
    jmp     .tl
.tl_done:
    mov     edi, 1
    lea     rsi, [s_nl]
    call    chat_str
    jmp     .exit0
.program:                                       ; the run, or the inputs: the third shard named from the first
    mov     rdi, [chat_shard1]
    call    str_len
    mov     rcx, rax
    cmp     rcx, 4000
    ja      .noshard3
    mov     rsi, [chat_shard1]
    mov     r8, -1                              ; the last "-00001-of-"
    xor     edx, edx
.s3:
    lea     rax, [rdx + 10]
    cmp     rax, rcx
    ja      .s3_done
    mov     rax, [rsi + rdx]
    cmp     rax, [shard_one]
    jne     .s3_n
    mov     ax, [rsi + rdx + 8]
    cmp     ax, [shard_one + 8]
    jne     .s3_n
    mov     r8, rdx
.s3_n:
    inc     rdx
    jmp     .s3
.s3_done:
    cmp     r8, -1
    je      .noshard3
    lea     rdi, [chat_shard3]
    inc     rcx                                 ; with its NUL
    rep     movsb
    lea     rax, [chat_shard3]
    mov     byte [rax + r8 + 5], '3'
    mov     rbx, [rsp + 16]                     ; --reply's ids
    test    rbx, rbx
    jz      .ret_mode
.ri:
    cmp     rbx, r12
    jae     .ret_mode
    mov     rax, [chat_n_reply]
    cmp     rax, MAX_REPLY_IDS
    jae     .usage
    mov     rsi, [r13 + rbx * 8]
    call    ct_id
    mov     rcx, [chat_n_reply]
    lea     rdx, [chat_reply_ids]
    mov     [rdx + rcx * 4], eax
    inc     qword [chat_n_reply]
    inc     rbx
    jmp     .ri
.ret_mode:
    mov     rax, [ct_mode]
    add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.noshard3:
    lea     rsi, [s_noshard3]
    xor     edi, edi
    call    ct_die
.decode:                                        ; the ids' pieces, one after the other
    test    r15, r15
    jnz     .usage
    mov     rbx, [rsp + 24]
.dl:
    cmp     rbx, r12
    jae     .exit0
    mov     rsi, [r13 + rbx * 8]
    call    ct_id
    mov     edi, eax
    call    chat_piece
    mov     edi, 1
    call    chat_out
    inc     rbx
    jmp     .dl
.pieces:                                        ; u32 n, per token: u8 end of generation, u32 length, the bytes
    test    r15, r15
    jnz     .usage
    mov     eax, [vsize]
    mov     [ct_wbuf], eax
    mov     edi, 1
    lea     rsi, [ct_wbuf]
    mov     edx, 4
    call    chat_out
    xor     ebx, ebx
.pl:
    cmp     rbx, [vsize]
    jae     .exit0
    mov     edi, ebx
    call    chat_is_eog
    mov     [ct_wbuf], al
    mov     edi, ebx
    call    chat_piece
    mov     [ct_wbuf + 1], edx
    push    rsi
    push    rdx
    mov     edi, 1
    lea     rsi, [ct_wbuf]
    mov     edx, 5
    call    chat_out
    pop     rdx
    pop     rsi
    mov     edi, 1
    call    chat_out
    inc     rbx
    jmp     .pl
.seedmax:
    lea     rsi, [s_seedmax]
    xor     edi, edi
    call    ct_die
.usage:
    lea     rsi, [s_usage]
    xor     edi, edi
    call    ct_die
.exit0:
    xor     edi, edi
    mov     eax, 60
    syscall

; ---- LA97: pieces with special tokens on (the server's text reuse)
; chat_piece_sp(edi = id) -> rsi = bytes, rdx = length: llama.cpp's token_to_piece with special tokens on, as the
; server's text reuse (LLAMA_SERVER_TEXT_REUSE) reads the cached and the prompt's ids: a control, unknown or
; user-defined token's text as it is (the end-of-generation ids count as control), a normal token's as chat_piece
; gives it, an unused or byte token nothing
global chat_piece_sp, chat_nvocab
; chat_nvocab() -> rax = the vocabulary's tokens
chat_nvocab:
    mov     rax, [vsize]
    ret

chat_piece_sp:
    mov     edi, edi
    cmp     rdi, [vsize]
    jae     .none
    push    rbx
    mov     ebx, edi
    call    chat_is_eog
    test    eax, eax
    jnz     .raw
    mov     rax, [token_types]
    mov     eax, [rax + rbx * 4]
    cmp     eax, 2                              ; unknown
    je      .raw
    cmp     eax, 3                              ; control
    je      .raw
    cmp     eax, 4                              ; user-defined
    je      .raw
    mov     edi, ebx
    pop     rbx
    jmp     chat_piece
.raw:
    mov     rax, [vstrings + rbx * 8]
    lea     rsi, [rax + 8]
    mov     rdx, [rax]
    pop     rbx
    ret
.none:
    lea     rsi, [ct_piece]
    xor     edx, edx
    ret
