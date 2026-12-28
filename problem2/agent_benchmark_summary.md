| Dataset | Algorithm | CV Mean | CV Std |
| --- | --- | --- | --- |
| iris | svc | 0.9600 | 0.0435 |
| iris | decision_tree | 0.9533 | 0.0380 |
| iris | random_forest | 0.9467 | 0.0298 |
| wine | svc | 0.9833 | 0.0248 |
| wine | random_forest | 0.9775 | 0.0238 |
| wine | decision_tree | 0.8821 | 0.0421 |
The variance in CV mean accuracy is relatively low for the iris dataset, with svc having the highest mean, followed by decision_tree and random_forest. For the wine dataset, the variance is higher, with svc having the highest mean, followed by random_forest and decision_tree.
Best for iris: svc
Best for wine: svc
