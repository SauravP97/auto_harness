## Experiment 4

In previous experiments we use to include the problems in the `development` set during the `harness scoring` phase. This can cause the model to write harnesses that are `overtrained` on the problems present in the development set. And the fact that these problems are included in the harness scoring phase, can lead to a false intuition that the harness is generally performing well.

```
Problem in Dev set = 15
Total Problems = 137

Auto Harness learning to generate specialized overtrained harnesses to solve those 15 dev set problems

Initial score of Base Harness = 44 / 137 = 32.12%
Best Overtrained Harness Score = (44+15) / 137 = 43.06%

The harness overtrained to solve those 15 problems in the dev-set, can lead to an overall performance jump of 11%.
```

Note: In this experiment we will not include the problems present in the dev-set to the scoring harness phase.