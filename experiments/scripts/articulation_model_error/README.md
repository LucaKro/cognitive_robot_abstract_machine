# Measuring the model error of the RBO articulation experiment

Research scripts behind the model error that
[#204](https://github.com/LucaKro/cognitive_robot_abstract_machine/pull/204) documents. They
are not part of the package. Each script takes its inputs as arguments or reads them by
relative path from a working folder laid out as `curve/`, `gap/`, `resid/`, `split/` and
`next/`; `next/evaluations.pkl` holds the pickled `JointEvaluation`s of a full RBO run. Run
every script with the project's interpreter, `CRAM_ORM_BUILD=never`, inside a memory cap.

| Script | Measures | Output |
| --- | --- | --- |
| `modelerror.py` | the model error from the residuals of whole-motion fits of at least 4 s | printed |
| `collect.py` | unexplained errors of predictions extrapolated from 10 / 25 / 50 % | `samples.pkl` |
| `gap.py` | unexplained errors inside a gap left in each fit, predicted from both edges | `gap.pkl` |
| `analyze_gap.py`, `hinge_why.py` | the gap and extrapolation curves, per kind, with and without the folding rule | printed |
| `resid_sim.py`, `analyze_resid.py` | candidate model errors simulated on each whole-motion fit and measured as `modelerror.py` does | `resid.pkl` |
| `gap_sim.py`, `analyze_gap_sim.py` | the gap measurement on simulated motions with a known model error | `gap_sim.pkl` |
| `split.py`, `split_curve.py` | each hypothesis's log posterior split into prior probability, belief, volume and observations at 10 % | `split.pkl`, `split_curve.pkl` |
| `analyze_split.py`, `compare.py` | those parts for the chosen against the best hypothesis of the other kind | printed |
| `summarize.py`, `reliability.py` | right kind, Brier score, reliability and spread coverage of a run's results | printed |

`split.py` was run on the sources of #204's head commit, the others on this branch.
