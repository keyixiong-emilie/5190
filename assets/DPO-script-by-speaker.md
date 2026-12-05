# Can We Do RLHF Without RL? — narration script (revised)

CIS 4190/5190 Deep Dive, Fall 2026 · Keyi Xiong, Shengdong Yao, Yilun Lu

Revised after the instructor feedback of Nov 27. Deck: `DPO-Deep-Dive-slides-revised.pptx` (17 slides: 15 narrated + 2 appendix).

- Target length: about 10:41 (1500 words, roughly 135 words per minute plus demo pauses). Hard limits are 8:00–12:00, so rehearse once with a timer and stay under 11:30.
- If you run long, cut the two chess sentences on slide 5 first.
- “On screen” in the running order says what the viewer sees: the slide, or the demo in the browser. Slides 9 and 11 are backups of what the demo shows and do not appear in the video.
- `[CLICK]` marks an on-click animation: new content appears on the slide. Click first, then say the sentence.
- Do not say your names in the recording; the title card and footers carry them.
- Each part is also in the speaker notes of the matching slide.

## Keyi Xiong — 576 words, about 3:56

### Slide 1 · Title · 0:00–0:12

Hi, and welcome to this CIS 5190 Deep Dive. Our question is: can you align a language model with human feedback without any reinforcement learning?

### Slide 2 · RLHF Takes Two Stages. DPO Takes One Loss · 0:12–0:48

Here is the usual recipe, called RLHF. You collect pairs of responses and ask people which one is better. Stage one trains a reward model on those choices. Stage two runs reinforcement learning to earn high reward, with a penalty for drifting away from the model you started with. In 2023, a paper called Direct Preference Optimization, or DPO, showed that you can replace both stages with a single loss. And it is a loss you already know from this class: logistic regression.

### Slide 3 · Where This Fits · 0:48–1:10

This builds on logistic regression, language models, and the RL module. By the end, you should be able to explain how comparisons become scalar rewards, why a policy already implies a reward, what beta controls, and when DPO has no finite optimum.

### Slide 4 · People Compare. A Hidden Score Decides · 1:10–2:10

*Screen: slide; three clicks. Point at the three marked points on the curve, middle one first.*

Start with what the data looks like. A person sees one prompt and two responses, A and B, and picks the better one.

**[CLICK]** The Bradley–Terry model is a model of how people make that choice. It says each response has a hidden score, a single number r, which we call its reward. People never report that number. They only compare.

**[CLICK]** The probability that A is preferred is a sigmoid of the gap between the two scores, the same sigmoid as in logistic regression.

**[CLICK]** Look at the curve. If A and B have the same score, A wins half the time. If A is one point ahead, it wins about seventy-three percent of the time. If A is one point behind, it can still win, but only about twenty-seven percent of the time. That randomness is the noise in human preferences.

### Slide 5 · Why Not Just Ask People for a Score? · 2:10–2:50

*Screen: one click, for the bottom box.*

Why not just ask people for a score, say from one to ten? Because people are not good at that. Is this answer a six or a seven? One person’s seven is another person’s nine, and the same person may answer differently tomorrow. A comparison is much easier: which one is better?

**[CLICK]** Bradley–Terry is the bridge. We collect only comparisons, and we recover the hidden scores from who beat whom. Chess ratings work the same way. Nobody asks a chess player how good they are. The Elo rating is inferred from wins and losses, using this same logistic curve.

### Slide 6 · From Win Counts Back to Scores · 2:50–3:56

*Screen: slide; three clicks. Keep the pointer on the A vs F row; pause after “from choices alone”.*

So how do we get numbers out of comparisons? Run the sigmoid backwards: a win rate of p implies a gap in reward of the log of p over one minus p.

**[CLICK]** Here are counts from our simulated dataset. Look at the first row. A won twenty-four times and lost twice. That is twelve-to-one odds. Under Bradley–Terry, the gap in reward is the log of those odds, about two point five. We got that number from choices alone. The gap we used to generate the data was two point two, so the estimate is close, but not exact. The second row is further off.

**[CLICK]** One pair alone is noisy, so we use every comparison. For each one we record the winner, y-w, and the loser, y-l, and we fit all the rewards at once by maximum likelihood. That loss is exactly logistic regression, where the logit is a difference of rewards.

**[CLICK]** Keep two facts in mind. Only differences are identified: add the same constant to every reward and nothing changes. And if one response never loses, its best reward is infinite. We will come back to that.

## Shengdong Yao — 491 words, about 3:32

### Slide 7 · DPO: Train the Policy on the Comparisons Directly · 3:56–5:18

*Screen: slide; three clicks. In box 3, rest the pointer on “same prompt”, then move to “the constant cancels”.*

RLHF takes these comparisons and fits an explicit reward model. Then it runs reinforcement learning to find a policy with high reward that stays close to a reference model, pi-ref. Beta sets how strong that pull is. DPO skips the reward model, and here is why it can.

**[CLICK]** That stage-two problem has an exact answer. The best policy is the reference model, reweighted by the exponential of the reward over beta. The full derivation is in the appendix slides.

**[CLICK]** Now read that formula backwards. One: solve it for the reward. You get beta times the log-ratio of the policy to the reference, plus a constant. So every policy implies a reward. Two: for a language model, that constant is impractical to compute, because it sums over all possible responses. But it depends only on the prompt. Three: the two responses in a comparison answer the same prompt, so they share the same constant. When we subtract their implied rewards, that constant drops out.

**[CLICK]** Plug that difference into the logistic loss, and this is the DPO loss. The first term belongs to the winner, the second to the loser. It is the Bradley–Terry loss, with the policy’s own implied reward in place of a reward model. No reward network, and no RL loop.

### Slide 8 · The Toy Problem: Where the Data Comes From · 5:18–6:06

*Screen: slide; two clicks. Do not read the six responses aloud.*

Now a problem small enough to check exactly. Where does the data come from? There is one prompt and six candidate responses, A to F, which we wrote ourselves. We gave each one a hidden reward: A is the best and F is the worst. C, the safe textbook answer, is the most likely response under the reference policy, at thirty percent.

**[CLICK]** There are no real annotators. To make one preference pair, we pick two different responses at random, and the one with the higher hidden reward wins with the Bradley–Terry probability. That random draw is the noise. We repeat this four hundred times.

**[CLICK]** The learner only sees who won. It never sees the hidden rewards.

### Slide 9 · Demo: Scores Recovered Without Asking for Scores · 6:06–6:46

*Screen: DEMO for the whole segment; this slide is not shown in the video. Scroll to “Where the preference data comes from”, then to the Reward chart. Drag Preference pairs to 50, point at bars A and B, then drag back to 400.*

Here is the demo. This card shows how the data were made. Now watch the reward chart while I change the number of pairs. With only fifty pairs, the learned rewards are rough. Look at A and B: B is ranked above A. With four hundred pairs, the order flips back, and every learned reward is within about zero point one of the hidden one. And nobody was asked for a score.

### Slide 10 · Demo: Both Routes Reach the Same Policy · 6:46–7:28

*Screen: DEMO, 400 pairs, β = 1. Press Play training after “directly on the policy” and let it run to the end. BEFORE “At step five” switch to this SLIDE (it shows everything at once): point at the first table row (0.055), move to the second row at “By the end”, then to the last bullet for “That is not luck”.*

Now the two routes. Route one, in blue, fits Bradley–Terry rewards and then applies the closed-form policy. Route two, in orange, is DPO: gradient descent directly on the policy. Press play. They take different paths, and they land on the same policy. At step five, the total variation distance between them is zero point zero five five. By the end it is below ten to the minus fourteen, which is just floating-point error. That is not luck. In this problem the DPO loss is the Bradley–Terry loss, written in different coordinates.

## Yilun Lu — 433 words, about 3:08

### Slide 11 · What β Controls · 7:28–8:18

*Screen: DEMO for the whole segment; this slide is not shown in the video. Point at A, then C, in the Reward chart and the Policy chart. Drag β to 0.10, then to 10, as you say each value.*

Now look at beta equals one. Response A has the highest learned reward, but the most likely answer is still C. Why? The policy is the reference model reweighted by reward, and the reference gave C thirty percent and A only five. Watch what happens when I change beta. At beta equals zero point one, A jumps to about ninety-eight percent. At beta equals ten, the policy is almost exactly the reference. And the reward bars never move. So in this toy experiment, the fitted reward differences stay the same across beta. Beta only changes how strongly the policy acts on them.

### Slide 12 · Failure Case: Response A Always Wins · 8:18–9:46

*Screen: DEMO first: set β back to 1.0, click “Response A always wins”, point at the Reward margin chart. At “So what does beta do now?” switch to this SLIDE (it shows everything at once): point at the middle column of the table, then the last column.*

Now the failure case. Suppose A beats every other response, every single time. This is the separable case we flagged earlier. A wins every comparison it appears in, so increasing A’s reward keeps improving the logistic objective. There is no finite best answer. On noisy data, the reward margin levels off near one half. Here it keeps climbing, by about two point three for every tenfold increase in steps. That is the natural log of ten: the margin grows like the log of the number of steps, and it never stops. Both routes do this, because they are the same logistic regression. Azar and co-authors pointed out this weakness of DPO in 2024. So what does beta do now? Look at the table, which uses the demo’s step sizes, after ten thousand steps. The margin is A’s implied reward minus the runner-up’s. Look down the middle column: it is seven point five three in every row. Now look at the last column. With that same reward gap, A gets ninety-nine point five percent probability at beta one, but only about eleven percent at beta ten. Same margin, three different policies. So beta still decides how far the policy has moved at a given step. What it no longer gives you is a place to stop. For any fixed beta, the policy keeps drifting toward always answering A.

### Slide 13 · Takeaways · 9:46–10:22

Three takeaways. One: comparisons are enough. The Bradley–Terry model estimates relative scores from “A beats B”, and fitting it is logistic regression. Two: a policy already implies a reward, up to a constant that cancels in a comparison. That turns RLHF into one logistic loss on the policy, which is DPO. Three: DPO inherits the failure of logistic regression on separable data. Beta controls how far the policy moves at a given step, but it cannot supply a finite optimum.

### Slide 14 · Check Your Understanding · 10:22–10:36

*Screen: slide.*

Here are two questions to check your understanding. Pause the video and try both. The answers are in the slide notes. Thanks for watching.

## Running order

| Time | Slide | Speaker | On screen | Clicks |
|---|---|---|---|---|
| 0:00–0:12 | 1 · Title | Keyi Xiong | slide | 0 |
| 0:12–0:48 | 2 · RLHF Takes Two Stages. DPO Takes One Loss | Keyi Xiong | slide | 0 |
| 0:48–1:10 | 3 · Where This Fits | Keyi Xiong | slide | 0 |
| 1:10–2:10 | 4 · People Compare. A Hidden Score Decides | Keyi Xiong | slide | 3 |
| 2:10–2:50 | 5 · Why Not Just Ask People for a Score? | Keyi Xiong | slide | 1 |
| 2:50–3:56 | 6 · From Win Counts Back to Scores | Keyi Xiong | slide | 3 |
| 3:56–5:18 | 7 · DPO: Train the Policy on the Comparisons Directly | Shengdong Yao | slide | 3 |
| 5:18–6:06 | 8 · The Toy Problem: Where the Data Comes From | Shengdong Yao | slide | 2 |
| 6:06–6:46 | 9 · Demo: Scores Recovered Without Asking for Scores | Shengdong Yao | demo | 0 |
| 6:46–7:28 | 10 · Demo: Both Routes Reach the Same Policy | Shengdong Yao | demo, then slide | 0 |
| 7:28–8:18 | 11 · What β Controls | Yilun Lu | demo | 0 |
| 8:18–9:46 | 12 · Failure Case: Response A Always Wins | Yilun Lu | demo, then slide | 0 |
| 9:46–10:22 | 13 · Takeaways | Yilun Lu | slide | 0 |
| 10:22–10:36 | 14 · Check Your Understanding | Yilun Lu | slide | 0 |
| 10:36–10:41 | 15 · Sources & Acknowledgements | no narration | slide | 0 |
| not shown | 16–17 · Appendix A and B (full derivation) | not narrated | not shown | 0 |

## What changed from the first version

| Instructor feedback | Change |
|---|---|
| Slow down on Bradley–Terry | One slide (about 45 s) became three (slides 4–6, about 2:45): what it models, why not ask for scores, how win counts become scores. RLHF vs DPO comes only after that (slide 7). |
| Slides 5–6: too much math, skip the derivation | Derivation moved to Appendix A and B and to the demo page. Slide 7 keeps two formulas, revealed one at a time, with the three ideas in words. |
| Slides 7–8 too fast and too full | The results are split over slides 9–12 and each segment has one main screen: slides 9 and 11 are narrated on the live demo; slides 10 and 12 start on the demo and end on the slide. Slides 4–8 build up on click; slides 9–12 have no animation. The step table went from five rows to two. |
| Audio problems around 4:30 | The whole demo section is re-scripted (slides 8–10) and must be re-recorded. |
| What data is the demo trained on? | New slide 8 and a new “Where the preference data comes from” card on the demo page: who wrote the six responses, the hidden rewards, how each pair is sampled, what the noise is. |
| No pptx submitted | Submit `DPO-Deep-Dive-slides-revised.pptx` together with the PDF. |
