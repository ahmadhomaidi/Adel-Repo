#!/bin/sh
set -e
cd /home/claude/rx
OMP_NUM_THREADS=1 python3 summarize_all.py > /dev/null 2>&1
python3 make_text.py | tail -1
(cd figs && OMP_NUM_THREADS=1 python3 make_figs_v4.py 6 7 8 9 10 | tail -1)
python3 make_letter.py
cd /home/claude/art/v4
node build.js results.json ADEL-Sent_JOIV_ID_v4.docx
node letter.js letter.json Response_to_Reviewers_ID.docx
