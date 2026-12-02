# Versions quoted in §A.5 (run with python3 -I versions.py).
import sys, numpy, scipy, sklearn, statsmodels, pandas, matplotlib
print("Python", sys.version.split()[0])
for m in (numpy, scipy, sklearn, statsmodels, pandas, matplotlib):
    print(m.__name__, m.__version__)
