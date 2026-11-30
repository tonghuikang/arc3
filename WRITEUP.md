Public LB 40th, Private LB (not released yet), likely Silver

Some fun facts

- In Milestone 1, I was in 4th place.
- In Milestone 2, I was in 7th place, with 3 teams ahead of me deciding not to open-source.

Unfortunately, this means that I missed both Milestone prizes by one place.

Key ideas

- Cache eviction
- fp4 cache
- No MTP (so that I can have one Mamba state per session, which allows me to decode more in parallel)
- Lightly tuned model
    On the same harness, the stock model scored [33.99, 27.93] and my fine-tune scored [31.25, 37.92, 36.27, 35.77] on the public leaderboard. I do not think this is significant evidence of better performance.

I will organize my writeup into multiple sections: harness, inference, post-training, AI coding, and some screenshots that I want to share and describe.


# Harness

Implementation

My harness was started without reference to the popular Tufa Labs Duck harness.
There are some differences from the Tufa Labs Duck harness.

- The harness has to store the results token-in token-out.
- I raise Python exceptions on game over and level clear, so the agent will stop.
- I have a level handover summary, which I do not evict the cache for, on level handovers.
- Each `execute()` call performs only one action.
- I built a visualization so I can mouse over and check the tokens.
- The image I gave is slightly different.
    It has grid numbers, which I think also makes it easier for me to review.

I do not think the above changes make the performance one standard deviation better than the winning Milestone 2 solution.

#### Some things I learnt

- I should have started from the Duck harness.
    I should have adopted many of the Duck harness's features earlier, such as showing the difference between the current frame and the next frame.
- Tokens-in tokens-out is the correct format to save the data, even if you are not planning to post-train.
- Just give the agent what it wants.
    The agent frequently prints ASCII of the board instead of rendering an image.
    This does not make sense to me if you look at which tokens the ASCII is composed of.
    For a long time, I instructed the agent to avoid printing ASCII and gave it only tools to render images, only to have the agent print the ASCII.
    Eventually, when I see the agent frequently spending tokens to do something, I will just give the agent what it wants by providing helper methods.
    With the helper methods, the agent could probably use fewer tokens to do the same thing.
- Tabulate how many tokens are wasted.
    If the agent frequently wastes tokens or actions, think whether you can remind the agent to stop doing it.
    For example, if the agent is frequently repeating the same path that leads to game over, you can add a reminder at game over.
- Focus on iterating on what matters.
    If you cannot prove that a prompt change is an improvement, there is no need to spend a lot of time on it.
    I realized the system prompt is hard to iterate on.
    Your change to the system prompt cannot easily influence the behavior of the 50th tool call.
    The game over reminder is much easier to iterate on.
    The upcoming agent reasoning after game over directly depends on your reminder.


# Inference

Key ideas

- KV cache eviction
- No speculative decoding, which allows for one Mamba state per session.
- fp4 cache

Key numbers and results

- KV pool: 2,318,976 tokens (66 sessions × 35,136 tokens per session)
- Decode width: 64
- Throughput: about 1,300 output tokens per second (median per minute over a full run)

KV cache eviction was the main idea I thought could differentiate my solution.
I already had this idea in Milestone 2, and I hoped that I could have won a prize in Milestone 2 and popularized this.

I think many other teams also arrived at this idea as well.
The idea is actually quite obvious.
You look at your KV cache and you wonder whether you really need to keep all of them.
Instead of keeping all the tokens in the context in the KV cache, the idea is to drop some of the KV cache.
Furthermore, Qwen Sparse Attention already does not read most of the KV cache on every decode.

I also made a visualization on what KV cache is being evicted: https://tonghuikang.github.io/cache-eviction/arc-agi-3/?focus=retained&pos=1794

[![What was evicted](https://raw.githubusercontent.com/tonghuikang/arc3/master/screenshots/eviction-visualization.png)](https://tonghuikang.github.io/cache-eviction/arc-agi-3/?focus=retained&pos=1794)

Each token is shaded by how many of the 12 attention layers still hold it.
You can see some correlation between what was retained and what was useful.
In this frame, most of the background is evicted, but the features, such as the rotated L, are not.

#### How my cache eviction works

- Each session keeps the first 512 tokens and the most recent 4,096 tokens.
- Everything in between competes for 27,584 slots, so each session retains 32,192 tokens.
    The logical context is still 262,144 tokens.
- Eviction happens in blocks of four tokens, and each attention layer chooses its own blocks to evict.
- The score of a block is the maximum attention over its tokens and all 24 query heads, averaged over the queries that could have attended to it.
    Scoring only starts 128 tokens after the block is written.
- The lowest-scoring blocks are evicted first, with ties evicting the older block.
- Eviction runs every 2,048 tokens, which is the chunked prefill size.
- Surviving blocks are moved together, so whole pages are freed back to the allocator.
- The Mamba state continues across the evicted history.

Cache eviction allows for:

- Packing more decode sequences together to achieve higher throughput
- Giving each session a fixed KV cache budget
- No need to bin-pack or predict how many tokens you need to decode

I would expect models to be trained with the ability to decide which parts of their cache to evict, instead of running compression.
With this, you can effectively get models with unlimited context.
There is currently some research on cache engineering, and I expect this to make it into mainstream models someday.

#### Some things I learnt

- It seems that the key ideas are: expert pruning > fp4 cache > cache eviction ~ embedding offloading ~ supervised fine-tuning to realign the model after pruning
    The Milestone prize solution did not explore any of these ideas.
- I totally missed expert pruning as an option.
    It should be an expectation that we should be decoding all 110 games in parallel.
    Based on this condition, I should have explored what could be removed from HBM, and concluded that experts should have been pruned.
- I only discovered that I could use fp4 KV cache when I had only one submission left.
    It increased my throughput from about 880 to about 1300 output tokens per second without an apparent loss in points per token.
    Even though none of the prize-winning solutions used an fp4 cache, the 4th-highest published solution did manage to get above 20 points with an fp4 cache.
- It is still quite amazing that you can take a 4-point solution up to probably 55 points with harness and inference engineering.


# Post-training

There are two data generation methods I experimented with for this competition.

#### Ideal trajectory generation

You generate the student chain of thought paragraph by paragraph.
At the end of each paragraph, another teacher agent decides which paragraph is better.
The teacher agent can have access to all the privileged information such as the best sequence of moves and the pitfalls. 

With such "coaching", the student agent solves the level with fewer tokens and actions.
Then we can train on such sequences, and repeat.

The teacher should also be self-improving too.
After guiding the student to completion, the teacher should review whether they have made the correct decision.
If there are decisions that are obviously wrong, instructions should be improved.

However, I discovered that this is a bad idea.
This means the student is always making the correct move.
Even though the tokens come from the student, it is still "off-policy", the student is training with the false assumption that it never makes mistakes.

I moved on to the next idea, the student will act themselves.
After the game is complete, we get the teacher to decide which of their actions is good.


#### Teaching the model ideal behavior at specific steps

The idea here is to take raw student traces, and annotate the parts where the student could have done better, and train on the better tokens.

These are the steps involved

- Take the (already tokenized) traces from the Kaggle runs.
- Select spans where I think the agent could have improved.
    In my toy example, I am training the model NOT to click on all green objects in Game bp35 level 1.
    I also trained the model not to do extensive meter reasoning, which wastes tokens.
- Run inference to reroll from the start of the spans.
- Get another agent to select the better spans.
- Train to produce the better spans (and maybe train to avoid the worse spans).
- In real rollouts, check whether the model still shows those behaviors.

In theory, this should work.
I also hope that this is how we will post-train models: take traces from production and learn what could have been done better.
This should provide far more specific signal than rewarding or penalizing a full sequence.

However, I was not able to make this successful either.
I think the amount of data I have used was too little.
I should have generated many more sequences and alternate completions, to at least prove that I can teach the model one thing.


#### Metrics

When I post-train, I think these metrics are interesting to look at:

- The entropy.
    Are you merely training the model to make predictions with a different confidence?
    If that is the case, you should just change the temperature parameter.
- Compare the training loss with the reference loss.
    Training loss alone is very noisy; it depends greatly on the tokens.
    You need to obtain the reference loss.
    At scale you might not want to do this for every token, but it is an indicator of whether you are training your model to predict the tokens with higher likelihood.
    Naively, when you train on a set of better sequences, you should get a better difference on a held-out set of sequences.

#### Money spent

- Around $1600 of my own money, on top of another $1100 of compute credits. I am grateful to a sponsor who provided me with some additional credits.

#### Some things I learnt

- Think in terms of token counts: rollout tokens, rollout throughput, training tokens, and training throughput.
    I need to have a good intuition of how much throughput I can achieve on a machine.
    You do want to fix your throughput before training.
    If you have access to 24 GPU-hours, it is worth using 4 hours to double your throughput for the remaining 20 hours.
- I should have started with toy models and toy problems before scaling up.
    My approach was to start with a big model and aim for a small improvement (not clicking all the greens in bp35).
    Given that I was not able to achieve the small improvement in the big model, I should have started with getting small improvements in the small model instead.
- In 2026, you should bet that most Kagglers still do not know how to RL models.
    If your objective is to get a gold medal, you should focus your efforts and money on inference engineering.
    I still hope that there will be Kaggle competitions that focus on post-training.
    (I have some comments on the Gemma 4 Developer Agent Competition, but the competition has not ended yet.)


# AI coding

I do not look at the code anymore.

There are some things I believe the agent will not do automatically, unless you give it a lot of autonomy and GPU resources.

- Use of the sessions API instead of chat completions
- Use of a fully token-in token-out format


AI is currently quite bad at calculating the upper bound given the GPU and environment specifications.
The answer is usually very different from the actual throughput achieved.

I think I should also optimize for my own learning.
One thing I should have done for inference engineering is to break down how much time each part takes, and how much memory each part takes.
They should add up to the total.
Otherwise, something is missing and the agent is expected to find it.
I would have learnt more this way, instead of asking to "increase overall throughput".

#### Some things I learnt

- I should be more comfortable with the frontier.
    I should not be limited to the ideas that I am familiar with.
    AI tools can help me understand advanced concepts that I have no prior experience in.
- Ask for the upper bound of latency.
    You want to have a good understanding why the system is not achieving optimal throughput.
    You want to enforce an accounting system, instead of asking for measurement every now and then.
- Actually try to break down and understand the system.
    I did try to understand how much HBM is spent between weights, KV cache, and hidden states, in my Milestone 2 solution comparison.
    If I had broken down how much memory is used by the experts, I could have arrived at the conclusion that experts can be pruned.
- Just try getting the agent to implement a baseline.
    You get to see what other competitors are experiencing.
- I should invest in a better memory system.
    You want a system that does not make the same mistake twice, and understands your preferences.
    There are multiple times I needed to tell the agent that individual latency does not matter, only throughput matters.
- I should invest in a better agent harness.
    There are many times the agent provided a final reply, when I simply point to something in their reply and ask "are you sure", they often backtracked on their reply.
    I would expect the agent to review their own work before answering me.
    There are many answers where I expect the answer to be recalled verbatim from their context.
    However, the agent needs to think for a long time before answering me.
    The model is already capable, but interacting with the agent is still a frustrating experience.
- I should invest in a better environment.
    Kaggle CLI is essential for my work.
    I no longer personally run notebooks on Kaggle anymore.
    However, the agent does not have a complete knowledge of the Kaggle CLI.
    For example, you cannot cancel a GPU run with the Kaggle CLI.
    I should rigorously document the details of Kaggle CLI.


# Screenshots

I have heavily invested in a system that allows me to look at the data, and I am sharing these with you.

#### Milestone 2 (Aug Week 3 to Sep Week 4)

https://huikang-lab.github.io/arc3-milestone-2/training.html?logpath=09-28-02-38&task=tr87-cd924810&run=0927-1715-20dd2d&trace=lv02&token=5220

These are my viewers as of Milestone 2: the rollouts, their filter scores, the training corpus, and the fine-tuning runs.
This is a training example.
Each token is shaded by how far training moved its logprob from the sampler's: green where the trained model likes it more, orange where it likes it less.
Here the agent writes code to print the board as ASCII, even though it was already given the image, which is the behavior I described in the harness section.
It writes code like this again and again in this trace.

[![Milestone 2 training example](https://raw.githubusercontent.com/tonghuikang/arc3/master/screenshots/milestone-2-training.png)](https://huikang-lab.github.io/arc3-milestone-2/training.html?logpath=09-28-02-38&task=tr87-cd924810&run=0927-1715-20dd2d&trace=lv02&token=5220)

#### Coaching (Aug Week 3 to Sep Week 5)

https://huikang-lab.github.io/arc3-coach/rollouts.html?suite=k3&task=su15-1944f8ab&run=0929-1509-c03d8b&trace=lv01&call=2

This is the ideal trajectory generation from the post-training section.
At each call, the student samples candidate paragraphs, and the teacher picks one.
The right panel shows the teacher's reasoning and the candidate it chose.
This is also the visualization from the harness section: each token is shaded by how unlikely the model found it, and you can mouse over any token.

[![Coached rollout](https://raw.githubusercontent.com/tonghuikang/arc3/master/screenshots/coach-coaching.png)](https://huikang-lab.github.io/arc3-coach/rollouts.html?suite=k3&task=su15-1944f8ab&run=0929-1509-c03d8b&trace=lv01&call=2)

#### Rerolls at specific points (Oct Week 1 to Oct Week 5)

https://huikang-lab.github.io/arc3-alternate-learning/labels.html?task=g50t-5849a774&level=1

This is the second post-training method, teaching the model ideal behavior at specific steps.
Each bar is a trace of g50t level 1, and each tick is a reroll point, coloured by its reroll reason.
Above the bars, each reroll reason is listed with what it means.
Across the 25 games, 12,404 points were rerolled and judged.

[![Reroll points on g50t level 1](https://raw.githubusercontent.com/tonghuikang/arc3/master/screenshots/alternate-learning-labels.png)](https://huikang-lab.github.io/arc3-alternate-learning/labels.html?task=g50t-5849a774&level=1)

This is the toy example from the post-training section.
At token 32,134 of bp35 level 1, the student decides to click all the greens.
The right panel shows the reroll reason, the ruling, and the alternates sampled from that point.

https://huikang-lab.github.io/arc3-alternate-learning/rollouts.html?suite=k3&agent=qwette&task=bp35-0a0ad940&run=1016-2034-ac4761&trace=lv01&token=32134

[![The click-all-greens reroll point](https://raw.githubusercontent.com/tonghuikang/arc3/master/screenshots/alternate-learning-reroll.png)](https://huikang-lab.github.io/arc3-alternate-learning/rollouts.html?suite=k3&agent=qwette&task=bp35-0a0ad940&run=1016-2034-ac4761&trace=lv01&token=32134)

#### On-policy rerolls (Oct Week 5)

https://huikang-lab.github.io/arc3-trace-rl/retrace.html?logpath=10-31-02-56&cycle=8&suite=k3&task=m0r0-492f87ba&run=1016-2034-0a8e34&trace=lv01&token=5992

In the previous iteration, I rerolled alternates on offline traces once, from the stock model, and trained on them for many steps.
The alternates were on-policy only at the start, and went stale as the weights moved.

What I am doing differently here is to regenerate the alternates after every weight update, from the current model.
The stem of each tree is still the frozen offline trace.

This was my final YOLO run (in hindsight I should have focused on inference and discovered expert pruning instead).

This is one point in cycle 8.
On the left is the frozen stem: after CLICK and SPACE did nothing, the agent decides to click the squares again.
On the right are the 64 alternates the cycle-8 model generated from that point, and the teacher agent's ruling: 8 better, 54 neutral, 2 worse.

[![A cycle-8 point with its regenerated alternates](https://raw.githubusercontent.com/tonghuikang/arc3/master/screenshots/trace-rl-retrace.png)](https://huikang-lab.github.io/arc3-trace-rl/retrace.html?logpath=10-31-02-56&cycle=8&suite=k3&task=m0r0-492f87ba&run=1016-2034-0a8e34&trace=lv01&token=5992)
