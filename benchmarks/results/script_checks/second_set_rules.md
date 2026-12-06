# The second outside set, fixed before the reader is changed (6 December 2026)

After the first run on Yang et al.'s 38 test files (`first_run_notes.md`), the reader is being changed to
follow habits of real notebooks it missed. Those 38 files are development material from now on. This file
fixes the next judgement before any of that work starts. It is committed before the first change to the reader.

## The files

The 100 notebooks Yang et al. sampled from GitHub and labelled by hand for the accuracy evaluation of their
paper (ASE 2022, RQ1): `evaluation_materials/sample-notebooks.zip` in
`github.com/malusamayo/GitHubAPI-Crawler`, commit `3aec5fa`, with `ground-truth.csv`.

- `sample-notebooks.zip`: `b645e3efb3fb5dcaf5dadb0b33d441d6816aede4af8a17ce482a5116f9896ca1`
- `ground-truth.csv`: `bb6a349d3514f08e695815e98af02d1f794bfe4d1a48f98c9ff686673b6e4efc`

Nobody on the project has opened a notebook of this set. Only the label file was read, to count the labels:
65 notebooks train a model; 20 have a preprocessing leak, 8 an overlap leak and 32 a multi-test leak. None of
the 38 test files has the same name as one of the 100.

## The rules

1. Only the 100 `.ipynb` files are read. The `.html` files in the archive carry Yang et al.'s own results
   and are not opened.
2. A label that starts with "Y" is a leak. "N" and an empty label (a notebook with no model) are no leak.
3. Preprocessing leak named: one of S1, S2, S3, S6, S7, S8. Overlap leak named: one of S4, S5, S9, S16.
   Multi-test leak named: S11. These are the sets of the first run; S11 is new because the 38 test files
   had no multi-test labels.
4. "Found" and "found or possible" are both reported, as in the first run. The headline is "found".
5. A notebook a tool cannot read counts as nothing named, and is listed as failed.
6. Two versions of the script check are run on the same files: the reader as it was in the first run
   (commit `5c80af3`) and the changed reader. The six other tools are run as well, with the mapping of the
   first run. Yang et al.'s own results (`analysis-result.csv`) are quoted next to them.
7. The run happens once, after the changes to the reader are committed. Nothing in the reader or in these
   rules changes after the numbers are seen. If a notebook turns out to be a copy of one of the 38 test
   files, it is left out and that is said.
8. The 38 test files are run again too, and reported as a development result.
