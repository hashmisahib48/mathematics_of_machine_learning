# Mathematics of Machine Learning Algorithms

Companion files for the Machine Learning Series by Mudassar Hussain Hashmi.

* `LEVEL_A_BEGINNER`: Level A, Beginner (ISBN 9798142692863)
* `LEVEL_B_ELEMENTARY`: Level B, Elementary
* `LEVEL_C_INTERMEDIATE`: Level C, Intermediate

Companion files for *Mathematics of Machine Learning Algorithms* (Level A of the Machine Learning series), by Mudassar Hussain Hashmi. ISBN 9798142692863.

Every program listing in the book is here, together with the output it printed and the scripts that draw the figures. The programs use Python, NumPy, SciPy, pandas, Matplotlib, statsmodels and scikit-learn; the versions are listed in Appendix A of the book.

## Layout

All chapters are in the folder `LEVEL_A_BEGINNER`.

```
LEVEL_A_BEGINNER/
  chNN/code/     the programs of the listings of Chapter NN
  chNN/verify/   the outputs those programs printed, which are the printed numbers of the chapter
  chNN/data/     small data files used by the programs, where a chapter needs them
  chNN/fig/      the scripts that draw the figures of the chapter
```

Run a program from inside its own folder, for example:

```bash
cd LEVEL_A_BEGINNER/ch03/code
python3 linreg.py
```

## Level B

`LEVEL_B_ELEMENTARY` has the same layout, one folder per chapter (`ch01` to `ch10`), plus `appA` for the programs of Appendix A. Level B uses scikit-learn 1.9.1, NumPy 2.5.3, SciPy 1.18.1, statsmodels 0.15.0, Matplotlib 3.11.2 and pandas 3.0.5.

## Level C

`LEVEL_C_INTERMEDIATE` has the same layout, one folder per chapter (`ch01` to `ch12`), plus `appA` for the programs of Appendix A. It uses the same versions as Level B.
