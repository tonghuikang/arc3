Public LB 40th, Private LB (not released yet), likely Silver

(Work in progress, will add more links and content later)

Some fun facts

- In milestone 1, I was in 4th place.
- In milestone 2, I was in 7th place, with 3 teams ahead of me deciding not to open-source.

Unfortunately, this means that I missed both milestone prizes by one place.

Key ideas

- Cache eviction
- fp4 cache
- No MTP (so that I can have one Mamba state per decode, which allows me to decode more in parallel)
- Lightly tuned model
    On the same harness, the stock model scored [33.99, 27.93] and my fine-tune scored [31.25, 37.92, 36.27, 35.77] on the public leaderboard.

I will organize my writeup into multiple sections: harness, inference, post-training, AI coding.


# Harness

Implementation

I built my harness from scratch.
There are some difference with the Tufa Labs Duck harness.

- The harness has to store the results token-in token-out.
- I raise Python exceptions on game over and level clear, so the agent will stop.
- I have a level handover summary, which I do not evict the cache for, on level handovers.
- Each `execute()` call performs only one action.
- I built a visualization so I can mouse over and check the tokens.
- The image I gave is slightly different.
    It has grid numbers, which I think also makes it easier for me to review.

I do not think the above changes makes makes the performance one standard deviation better than the winning Milestone 2 solution

I do get token-in token-out generation, which has been useful for looking at the data, and for post-training.

Some things I learnt

- I should have started from the Duck harness.
    I should have adopted many of the Duck harness's features earlier, such as showing the difference between the current frame and the next frame.
- Tokens-in tokens-out is the correct format to save the data, even if you are not planning to post-train.
- Just give the agent what it wants.
    The agent frequently prints ASCII of the board instead of rendering an image.
    This does not make sense to me if you look at which tokens the ASCII is composed of.
    For a long time, I instructed the agent to avoid printing ASCII and gave it only tools to render images, only to have the agent print the ASCII.
- Tabulate how many tokens are wasted.
    For example, if the agent needs to write code to render ASCII, you should give the agent a function to call that prints the ASCII it wants.
- Focus on iterating on what matters.
    If you cannot prove that a prompt change is an improvement, there is no need to spend a lot of time on it.
- Improve the prompt engineering process.
    For example, at GameOver you have a reminder of what the agent should be doing.
    What is the best prompt to get the agent to understand why it died?
    Again, focus only on places where you can prove an improvement.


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
I already had this idea in milestone 2, I hoped that I could have won a prize in milestone 2 and popularize this.

I think many other teams also arrived at this idea as well.
The idea is actually quite obvious.
You look at your KV cache and you wonder do you really need to keep all of them.
Instead of keeping all the tokens in the context in the KV cache, the idea is to drop some of the KV cache.
Furthermore, Qwen Sparse Attention already do not read most of the KV cache on every decode.

I also made a visualization on what KV cache is being evicted: https://tonghuikang.github.io/cache-eviction/arc-agi-3
Each token is shaded by how many of the 12 attention layers still hold it.
You can see some coorelation between that was evicted versus what was retained.

How my cache eviction works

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
There is currently some research on cache engineering, and I expect this makes it into mainstream models someday.

Some things I learnt
- It seems that the key ideas are: expert pruning > fp4 cache > cache eviction ~ embedding offloading ~ supervised finetuning to original model.
    The mliestone prize solution did not explore any of these ideas.
- I totally missed expert pruning as an option.
    It should be an expectation that we should be decoding all 110 games in parallel.
    Based on this condition, I should have explored what could be removed from HBM, and conclude that experts should have been pruned.
- I only discovered that I could use fp4 KV cache when I had only one submission left.
    It increased my throughput from about 880 to about 1300 output tokens per second without an apparent loss in points per token.
    Even though none of the prize-winning solutions used an fp4 cache, the 4th-highest published solution did manage to get above 20 points with an fp4 cache.
- It is still quite amazing that you can take a 4-point solution up to probably 55 points with harness and inference engineering.


# Post-training

This is my research question: what is the minimum number of tokens needed to teach the agent one thing in the weights?

This is how I approached my initial fine-tuning process:

- Take the (already tokenized) traces from the Kaggle runs.
- Select spans where I think the agent could have improved.
    In my toy example, I am training the model NOT to click on all green objects in Game bp35 level 1, and not to do extensive meter reasoning, which wastes tokens.
- Run inference to reroll from the start of the spans.
- Get another agent to select the better spans.
- Train to produce the better spans (and maybe train to avoid the worse spans).
- In real rollouts, check whether the model still shows those behaviors.

In theory, this should work.
I also hope that this is how we will post-train models: take traces from production and learn what could have been done better.
I hope this is far more token-efficient than training on full rollouts, which have mistakes mixed in.
However, I was not able to make this work.

I have also tried another trajectory generation method.
You generate the chain of thought paragraph by paragraph, and another agent decides which paragraph is better.
The main agent should then be better at solving the level, with more efficient actions and fewer tokens.
However, I discovered that this is bad: you are training an agent that to believe that it never makes mistakes.
In any case, this still shows a feasible number of tokens with which you can train the agent to solve the problem.

When I post-train, I think these metrics are interesting to look at:

- The entropy.
    Are you merely training the model to make predictions with a different confidence?
    If that is the case, you should just change the temperature parameter.
- Compare the training loss with the reference loss.
    Training loss alone is very noisy; it depends greatly on the tokens.
    You need to obtain the reference loss.
    At scale you might not want to do this for every token, but it is an indicator of whether you are training your model to predict the tokens with higher likelihood.
    Naively, when you train on a set of better sequences, you should get a better difference on a held-out set of sequences.
    After thinking about this more, I do not think this should necessarily be the case.

I also tried the following algorithms, unintentionally popularized by Thinking Machines:

- Score centering.
    This brought into mainstream discussion whether you are training your model to fit the sampler.
    With this, I realized that I might have been fitting my training to the top-k sampler.
    I tried training on the same dataset again, but it still did not achieve my objectives.
- DiMuon.
    Someone also reverse-engineered DiMuon, and I tried it on my setup.
    I do not really see a difference, and I am not sure where to look.
    I still need to learn the key idea behind why DiMuon is better than AdamW.

Money spent

- Around $1600 of my own money, along with another $1100 of compute credits. I am grateful to a sponsor who provided me with some additional credits.

What I learnt

- Think in terms of token counts: rollout tokens, rollout throughput, training tokens, and training throughput.
- You do want to fix your throughput before training.
    If you have access to 24 GPU-hours, it is worth using 4 hours to double your throughput for the remaining 20 hours.
- My approach has been to start with a big model and small improvements.
    If the big model can learn the small improvements, you have the confidence to throw more GPU resources at the problem.
    The issue with starting with small models is that they cannot achieve even the small improvements.
- I think it is good to have hands-on experience with how difficult post-training is, instead of theorizing about what post-training should be.
- I think post-training publications post a sample of their traces on Github.
    You can host 1GB of data on Github pages for free.
- I should have started trying training toy models first, before scaling up.
    I think I should build a better intuition on what successful post-training is like, before training larger models.
    However, it is difficult for ARC-AGI-3, where you need to start with a powerful model.
- In 2026, you should bet that most Kagglers still do not know how to RL models.
    If your objective is to get a gold medal, you should focus your efforts and money on inference engineering.
    I still hope that there will be Kaggle competitions that focuses on post-training.
    (I have some comments on Gemma 4 Developer Agent Competition, but the competition has not ended yet)


# AI coding

I do not look at the code anymore.

There are some things I believe the agent will not do automatically, unless you give it a lot of autonomy and GPU resources.

- Use of the sessions API instead of chat completions
- Use of a fully token-in token-out format

There were multiple times I needed to remind the AI of the following:

- Individual latency does not matter.
    Only throughput matters.
    The agent kept reporting single-session speed when I only cared about full throughput.
- Do not overflow the KV cache, and do not disable CUDA graphs.
    The agent repeatedly allowed KV cache overflow, set the wrong number of Mamba slots, and allowed decode batch sizes that were not captured by CUDA graphs.
- The deadline is not an excuse to skip the hard path.
    The agent suggested skipping the fp4 kernel work because the competition closed in two days.

AI is currently quite bad at calculating the upper bound given the GPU and environment specifications.
The answer is usually very different from the actual throughput achieved.

I think I should also optimize for my own learning.
One thing I should have done for inference engineering is to break down how much time each part takes, and how much memory each part takes.
They should add up to the total.
Otherwise, something is missing and the agent is expected to find it.
I would have learnt more this way, instead of asking to "increase overall throughput".

Things I learnt

- I should be more comfortable with the frontier.
- Actually try to break down and understand the system
    For the 48-way decode, how much time is spent on each layer, and on each operation.
    I did try to understand how much HBM is spent on every part of the system.
    I should make the accounting consistently happening on every iteration, instead of being one-off.
- Just try getting the agent to implement something baseline. You get to see what other competitors are experiencing.
- I should invest in a better memory system.
    You want a system that does not make the same mistake twice, and understands your preferences.

- I should invest in better systems. How Kaggle API is called.


# Artifacts

https://huikang-lab.github.io/arc3-milestone-2

https://huikang-lab.github.io/arc3-coach

https://huikang-lab.github.io/arc3-trace-rl

https://github.com/huikang-lab/arc3-alternate-learning
