# Can We Do RLHF Without RL? Direct Preference Optimization as Logistic Regression

CIS 4190/5190 Deep Dive, Fall 2026
Authors: Keyi Xiong, Shengdong Yao, Yilun Lu
License: MIT (see `LICENSE`)

## Run it

Double-click `index.html`. There is no build step, no server, and no network
request. Everything is plain HTML, CSS and JavaScript with no external libraries.

## Files

| File | What it does |
| --- | --- |
| `index.html` | Page structure and explanatory text |
| `style.css` | Styling, light and dark themes |
| `dpo-core.js` | All numerics: data sampling, Bradley–Terry loss, DPO loss, both training routes |
| `app.js` | Controls, SVG charts, tooltips |
| `verify.js` | Optional Node script that reproduces the numbers quoted in the slides and video (`node verify.js`) |

## The toy problem

One prompt ("Explain overfitting in one sentence."), six candidate responses
that we wrote ourselves, a reference policy `pi_ref`, and a hidden "human"
reward. No real annotators are involved.

| Response | A | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| `pi_ref` | 0.05 | 0.10 | 0.30 | 0.25 | 0.20 | 0.10 |
| hidden reward | 1.2 | 0.6 | 0.2 | -0.3 | -0.7 | -1.0 |

Each preference pair is sampled as follows: pick two different responses `i`,
`j` uniformly at random; `i` wins with probability
`sigmoid(r_true[i] - r_true[j])` (the Bradley–Terry model), otherwise `j` wins.
That random draw is the only noise. The generator is seeded (mulberry32), so
the same settings always give the same data. In the failure case ("Response A
always wins"), A wins every comparison it appears in and comparisons among
B–F stay noisy.

- Route 1 (Bradley–Terry reward fit + closed-form KL-optimal policy): fit rewards by logistic regression, then apply the closed-form
  KL-optimal policy `pi*(y) ∝ pi_ref(y) exp(r(y)/beta)`.
- Route 2 (DPO): gradient descent on the DPO loss over the policy logits.

Fixed settings: 10,000 full-batch gradient steps; Route 1 step size 2;
Route 2 step size `0.5 * 2 / beta^2` (or `2 / beta^2` with "Match step sizes").
The default dataset is 400 pairs with seed 7.
