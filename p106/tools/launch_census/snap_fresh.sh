#!/usr/bin/env bash
# A snapshot's fresh buffers (LA58): a buffer the server allocates inside a window (census r11: 4 MiB on card 0 in the
# prompt's first pass) is dumped after the window but not before it. Its "before" content is a new allocation's, so
# it is given as zeros: a zero-filled before file next to the others and its line in index.tsv, so every window of a
# card lists the same buffers. The window must write such a buffer before reading it; the compare with its "after"
# dump checks that. Idempotent; prints what it added.
#   snap_fresh.sh <snapshot folder>
set -eu
snap=${1:?snapshot folder}
add=$(awk -F'\t' '
    { w = $1; sub(/^(before|after)/, "", w); kind = substr($1, 1, length($1) - length(w)) }
    kind == "before" { have[w "|" $7 "|" $3] = 1; if (!((w "|" $7) in line)) line[w "|" $7] = $2 }
    kind == "after"  { after[w "|" $7 "|" $3] = $4 }
    END {
        for (k in after) {
            if (k in have) continue
            split(k, p, "|")
            a = p[3]; sub(/^0x/, "", a)
            printf "before%s\t%s\t%s\t%s\tbefore%s_d%s_%s_%s.bin\tok\t%s\n", p[1], line[p[1] "|" p[2]], p[3], after[k], p[1], p[2], line[p[1] "|" p[2]], a, p[2]
        }
    }' "$snap/index.tsv")
[ -n "$add" ] || { echo "no fresh buffers"; exit 0; }
printf '%s\n' "$add" | while IFS=$'\t' read -r what line addr n name ok dev; do
    head -c "$n" /dev/zero > "$snap/$name"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$what" "$line" "$addr" "$n" "$name" "$ok" "$dev" >> "$snap/index.tsv"
    echo "card $dev, window ${what#before}: $addr ($n bytes) fresh in the window, before dump given as zeros ($name)"
done
