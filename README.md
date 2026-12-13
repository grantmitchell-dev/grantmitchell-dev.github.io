# Agent-Coordinated Trust Regions for High-Dimensional Design Optimization

[![Portfolio](https://img.shields.io/badge/Portfolio-grantmitchell--dev.github.io-10B981?style=flat-square)](https://grantmitchell-dev.github.io)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Grant_Mitchell-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://linkedin.com/in/grant-mitchell-a0a4aa311)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![BoTorch](https://img.shields.io/badge/BoTorch-GPyTorch-6E6E6E?style=flat-square)

**Grant Mitchell** · Applied Mathematics (Decision and Control), Harvard

---

## Overview

Engineering design problems can involve many parameters at once, with an expensive simulation or physical test behind every evaluation. Bayesian optimization is adaptive: it uses each result to choose the next run, which can reach good designs in fewer trials. It struggles as the number of parameters grows, and TuRBO addresses this by searching inside local trust regions instead of the whole space.

This project extends TuRBO by treating each trust region as an **agent** under a shared **coordinator**:

- **Global-state coordinator:** tracks where every agent has searched, so agents stop duplicating work
- **Agent-to-agent communication:** agents share what they've learned about the design space
- **Smart restarts:** a stalled agent restarts in unexplored territory instead of at random

The goal is fewer wasted simulation runs and more insight per evaluation.

<p align="center">
  <img src="images/tr-map-run3-6agents.png" width="560" alt="Trust-region map for a six-agent run on the Branin benchmark">
  <br>
  <sub>Six-agent run on the Branin benchmark. Faded boxes trace each trust region's history; stars mark current centers.</sub>
</p>

## Repository layout

```
.
├── TuRBO-surgery/
│   ├── customized_TuRBO.ipynb      # TuRBO in BoTorch + agent coordination
│   └── standard_TuRBO.ipynb        # baseline for comparison
├── agentwork/
│   └── special_features.py         # trust-region geometry, point tracking, restarts, history
├── externalcode/                   # TuRBO-1 / TuRBO-m foundations (BoTorch, GPyTorch)
├── latex_math.ipynb                # key math for Bayesian optimization
├── *_plots/Branin/                 # trust-region maps from benchmark runs
└── index.html, images/             # portfolio site
```

## Quick links

| | |
| --- | --- |
| Agent-coordinated TuRBO | [`TuRBO-surgery/customized_TuRBO.ipynb`](TuRBO-surgery/customized_TuRBO.ipynb) |
| Baseline TuRBO | [`TuRBO-surgery/standard_TuRBO.ipynb`](TuRBO-surgery/standard_TuRBO.ipynb) |
| Agent toolkit | [`agentwork/special_features.py`](agentwork/special_features.py) |
| Math notes | [`latex_math.ipynb`](latex_math.ipynb) |

## Reference

Eriksson, D., Pearce, M., Gardner, J., Turner, R. D., & Poloczek, M. (2019). *Scalable Global Optimization via Local Bayesian Optimization.* NeurIPS.
