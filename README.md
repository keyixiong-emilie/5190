# CIS 5190 DPO Deep Dive

Materials for the Fall 2026 CIS 4190/5190 Deep Dive presentation:
**“Can We Do RLHF Without RL?”**

Authors: Keyi Xiong, Shengdong Yao, and Yilun Lu.

## Repository contents

### `assets/`

- `DPO-Deep-Dive-slides-revised.pptx` — editable PowerPoint deck (revised after instructor feedback; 15 narrated slides + 2 appendix slides, script in the speaker notes)
- `DPO-Deep-Dive-slides-revised.pdf` — the same slides as PDF
- `DPO-script-by-speaker.md` — narration script by speaker, running order, and a list of what changed
- `captions-draft.srt`, `captions-draft.vtt` — draft captions from the script with estimated timings; re-time against the final recording
- `dpo-demo.zip` — packaged interactive demo (`index.html` at the top level)

### `demo/`

Extracted interactive DPO demonstration. Open `demo/index.html` directly in a
browser; it uses plain HTML, CSS, and JavaScript with no build step or network
requests.

To verify the numerical examples with Node.js:

```bash
node demo/verify.js
```

See [`demo/README.md`](demo/README.md) for details.

### `docs/`

A copy of `demo/`, served by GitHub Pages:
<https://keyixiong-emilie.github.io/5190/>

## Topic

The presentation explains how the Bradley–Terry model turns pairwise
preferences into scalar rewards (logistic regression on reward differences),
why a policy already implies a reward so that RLHF collapses into the single
DPO loss, and demonstrates that DPO and the two-stage reward-model route
converge to the same policy in a finite toy problem. The full derivation from
the KL-regularized RLHF objective is in the appendix slides and on the demo
page. It also covers the
separable-data failure case and the role of the regularization parameter
`beta`.

## License

The demo source is released under the MIT License; see
[`demo/LICENSE`](demo/LICENSE). Presentation materials remain attributed to
their authors.
