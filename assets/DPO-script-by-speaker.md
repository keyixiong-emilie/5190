# Can We Do RLHF Without RL? — narration script (revised)

CIS 4190/5190 Deep Dive, Fall 2026 · Keyi Xiong, Shengdong Yao, Yilun Lu

Revised after the instructor feedback of Nov 27. Deck: `DPO-Deep-Dive-slides-revised.pptx` (17 slides: 15 narrated + 2 appendix).

- Target length: about 10:32 (1396 words, roughly 135 words per minute plus demo pauses). Hard limits are 8:00–12:00, so rehearse once with a timer and stay under 11:30.
- If you run long, cut in this order: the two chess sentences on slide 5, then the “A against C” example on slide 6.
- `[CLICK]` marks an on-click animation: new content appears on the slide. Click first, then say the sentence.
- Do not say your names in the recording; the title card and footers carry them.
- Each part is also in the speaker notes of the matching slide.

## Keyi Xiong — 587 words, about 3:58

### Slide 1 · Title · 0:00–0:12

Hi, and welcome to this CIS 5190 Deep Dive. Our question is: can you align a language model with human feedback without any reinforcement learning?

### Slide 2 · RLHF Takes Two Stages. DPO Takes One Loss · 0:12–0:48

Here is the usual recipe, called RLHF. You collect pairs of responses and ask people which one is better. Stage one trains a reward model on those choices. Stage two runs reinforcement learning to earn high reward, with a penalty for drifting away from the model you started with. In 2023, a paper called Direct Preference Optimization, or DPO, showed that you can replace both stages with a single loss. And it is a loss you already know from this class: logistic regression.

### Slide 3 · Where This Fits · 0:48–1:10

This builds on logistic regression, language models, and the RL module. By the end, you should be able to explain how comparisons become scalar rewards, why a policy already implies a reward, what beta controls, and when DPO has no finite optimum.

### Slide 4 · People Compare. A Hidden Score Decides · 1:10–2:10

*Screen: three clicks on this slide; point at the three marked points on the curve.*

Start with what the data looks like. A person sees one prompt and two responses, and picks the better one. We call the chosen response y-w, the winner, and the other one y-l, the loser.

**[CLICK]** The Bradley–Terry model is a model of how people make that choice. It says each response has a hidden score, a single number r, which we call its reward. People never report that number. They only compare, and the response with the higher score is more likely to win.

**[CLICK]** How much more likely? Take the gap between the two scores and pass it through a sigmoid, the same sigmoid as in logistic regression.

**[CLICK]** Look at the curve. If the gap is zero, it is a coin flip. If the gap is one, the better response wins about seventy-three percent of the time. At a gap of three, ninety-five percent. It never reaches one hundred, because people are noisy.

### Slide 5 · Why Not Just Ask People for a Score? · 2:10–2:50

*Screen: one click, for the bottom box.*

Why not just ask people for a score, say from one to ten? Because people are not good at that. Is this answer a six or a seven? One person’s seven is another person’s nine, and the same person may answer differently tomorrow. A comparison is much easier: which one is better?

**[CLICK]** Bradley–Terry is the bridge. We collect only comparisons, and we recover the hidden scores from who beat whom. Chess ratings work the same way. Nobody asks a chess player how good they are. The Elo rating is inferred from wins and losses, using this same logistic curve.

### Slide 6 · From Win Counts Back to Scores · 2:50–3:58

*Screen: three clicks; point at the A vs F row, then the A vs C row.*

So how do we get numbers out of comparisons? Run the sigmoid backwards. If one response wins a fraction p of the time, the gap in reward is the log of p over one minus p.

**[CLICK]** Here are real counts from our demo. Response A met response F twenty-six times and won twenty-four. That is ninety-two percent, which implies a gap of about two point five. The hidden gap we used to generate the data was two point two. So we recovered a difference in reward without ever asking for a score. But look at A against C. Thirteen wins out of twenty-three implies a gap of zero point three, when the truth is one.

**[CLICK]** A single pair is noisy. So we fit all the rewards to all the comparisons at once, by maximum likelihood. That loss is exactly logistic regression, where the logit is a difference of rewards.

**[CLICK]** Keep two facts in mind. Only differences are recovered: add the same constant to every reward and nothing changes. And if one response never loses, its best reward is infinite. We will come back to that.

## Shengdong Yao — 436 words, about 3:24

### Slide 7 · DPO: Train the Policy on the Comparisons Directly · 3:58–5:14

*Screen: three clicks; point at each numbered box as you say one, two, three.*

RLHF takes these comparisons and fits an explicit reward model. Then it runs reinforcement learning to find a policy with high reward that stays close to a reference model, pi-ref. Beta sets how strong that pull is. DPO skips the reward model, and here is why it can.

**[CLICK]** That stage-two problem has an exact answer. The best policy is the reference model, reweighted by the exponential of the reward over beta. The full derivation is in the appendix slides.

**[CLICK]** Now read that formula backwards. One: solve it for the reward. You get beta times the log-ratio of the policy to the reference, plus a constant. So every policy implies a reward. Two: that constant is impossible to compute for a language model, but it depends only on the prompt. Three: Bradley–Terry only needs the difference between two rewards for the same prompt, so the constant cancels.

**[CLICK]** Plug that difference into the logistic loss, and this is the DPO loss. It is the Bradley–Terry loss, with the policy’s own implied reward in place of a reward model. No reward network, and no RL loop.

### Slide 8 · The Toy Problem: Where the Data Comes From · 5:14–6:02

*Screen: two clicks.*

Now a problem small enough to check exactly. Where does the data come from? There is one prompt and six candidate responses, A to F, which we wrote ourselves. We gave each one a hidden reward: A is the best and F is the worst. The reference model mostly gives the safe textbook answer, C.

**[CLICK]** There are no real annotators. To make one preference pair, we pick two different responses at random, and the one with the higher hidden reward wins with the Bradley–Terry probability. That random draw is the noise. We repeat this four hundred times.

**[CLICK]** The learner only sees who won. It never sees the hidden rewards.

### Slide 9 · Demo: Scores Recovered Without Asking for Scores · 6:02–6:40

*Screen: switch to the demo. Scroll to “Where the preference data comes from”, then to the Reward chart. Drag Preference pairs to 50, then back to 400. The slide is the backup of what the demo shows.*

Here is the demo. This card shows how the data were made. Now watch the reward chart while I change the number of pairs. With only fifty pairs, the learned rewards are rough: B is even ranked above A. With four hundred pairs, every learned reward is within about zero point one of the hidden one. And nobody was asked for a score.

### Slide 10 · Demo: Both Routes Reach the Same Policy · 6:40–7:22

*Screen: still on the demo, 400 pairs, β = 1. Press Play training after “directly on the policy”. Point at “Gap between the two policies”. Return to this slide for the last two sentences.*

Now the two routes. Route one, in blue, fits Bradley–Terry rewards and then applies the closed-form policy. Route two, in orange, is DPO: gradient descent directly on the policy. Press play. They take different paths, and they land on the same policy. The gap between them falls from about five percent to below ten to the minus fourteen, which is just floating-point error. That is not luck. In this problem the DPO loss is the Bradley–Terry loss, written in different coordinates.

## Yilun Lu — 373 words, about 3:05

### Slide 11 · What β Controls · 7:22–8:12

*Screen: on the demo: point at the Reward chart, then the Policy chart. Drag β to 0.10, then to 10, as you say each value. The slide is the summary; two clicks.*

Now look at beta equals one. Response A has the highest learned reward, but the most likely answer is still C. Why? The policy is the reference model reweighted by reward, and the reference gave C thirty percent and A only five.

**[CLICK]** Watch what happens when I change beta. At beta equals zero point one, A jumps to about ninety-eight percent. At beta equals ten, the policy is almost exactly the reference. And the reward bars never move.

**[CLICK]** So beta does not change what is learned. It changes how strongly we act on it.

### Slide 12 · Failure Case: Response A Always Wins · 8:12–9:37

*Screen: on the demo: set β back to 1.0, click “Response A always wins”, point at the Reward margin chart. For the table, drag β from 1 to 3 to 10 and point at “DPO probability of response A”. Three clicks on the slide.*

Now the failure case. Suppose A beats every other response, every single time. This is the separable case we flagged earlier. Raising A’s reward always lowers the loss, so there is no finite best answer.

**[CLICK]** On noisy data, the reward margin levels off near one half. Here it keeps climbing, by about two point three for every tenfold increase in steps. That is the natural log of ten: the margin grows like the log of the number of steps, and it never stops. Both routes do this, because they are the same logistic regression. Azar and co-authors pointed out this weakness of DPO in 2024.

**[CLICK]** So what does beta do now? At any fixed step, it still matters. After ten thousand steps, the margin is the same for every beta, but the probability of A is ninety-nine percent at beta one, forty-six percent at beta three, and eleven percent at beta ten.

**[CLICK]** What beta no longer gives you is a place to stop. For any fixed beta, the policy keeps drifting toward always answering A.

### Slide 13 · Takeaways · 9:37–10:13

Three takeaways. One: comparisons are enough. The Bradley–Terry model recovers hidden scores from “A beats B”, and fitting it is logistic regression. Two: a policy already implies a reward, up to a constant that cancels in a comparison. That turns RLHF into one logistic loss on the policy, which is DPO. Three: DPO inherits the failure of logistic regression on separable data. Beta controls how far the policy moves at a given step, but it cannot supply a finite optimum.

### Slide 14 · Check Your Understanding · 10:13–10:27

Here are two questions to check your understanding. Pause the video and try both. The answers are in the slide notes. Thanks for watching.

## Running order

| Time | Slide | Speaker | Clicks |
|---|---|---|---|
| 0:00–0:12 | 1 · Title | Keyi Xiong | 0 |
| 0:12–0:48 | 2 · RLHF Takes Two Stages. DPO Takes One Loss | Keyi Xiong | 0 |
| 0:48–1:10 | 3 · Where This Fits | Keyi Xiong | 0 |
| 1:10–2:10 | 4 · People Compare. A Hidden Score Decides | Keyi Xiong | 3 |
| 2:10–2:50 | 5 · Why Not Just Ask People for a Score? | Keyi Xiong | 1 |
| 2:50–3:58 | 6 · From Win Counts Back to Scores | Keyi Xiong | 3 |
| 3:58–5:14 | 7 · DPO: Train the Policy on the Comparisons Directly | Shengdong Yao | 3 |
| 5:14–6:02 | 8 · The Toy Problem: Where the Data Comes From | Shengdong Yao | 2 |
| 6:02–6:40 | 9 · Demo: Scores Recovered Without Asking for Scores | Shengdong Yao | 0 |
| 6:40–7:22 | 10 · Demo: Both Routes Reach the Same Policy | Shengdong Yao | 0 |
| 7:22–8:12 | 11 · What β Controls | Yilun Lu | 2 |
| 8:12–9:37 | 12 · Failure Case: Response A Always Wins | Yilun Lu | 3 |
| 9:37–10:13 | 13 · Takeaways | Yilun Lu | 0 |
| 10:13–10:27 | 14 · Check Your Understanding | Yilun Lu | 0 |
| 10:27–10:32 | 15 · Sources & Acknowledgements | no narration | 0 |
| not shown | 16–17 · Appendix A and B (full derivation) | not narrated | 0 |

## What changed from the first version

| Instructor feedback | Change |
|---|---|
| Slow down on Bradley–Terry | One slide (about 45 s) became three (slides 4–6, about 2:45): what it models, why not ask for scores, how win counts become scores. RLHF vs DPO comes only after that (slide 7). |
| Slides 5–6: too much math, skip the derivation | Derivation moved to Appendix A and B and to the demo page. Slide 7 keeps two formulas, revealed one at a time, with the three ideas in words. |
| Slides 7–8 too fast and too full | Every chart slide now opens with the chart only; text and tables appear on click. The step table went from five rows to two. |
| Audio problems around 4:30 | The whole demo section is re-scripted (slides 8–10) and must be re-recorded. |
| What data is the demo trained on? | New slide 8 and a new “Where the preference data comes from” card on the demo page: who wrote the six responses, the hidden rewards, how each pair is sampled, what the noise is. |
| No pptx submitted | Submit `DPO-Deep-Dive-slides-revised.pptx` together with the PDF. |
