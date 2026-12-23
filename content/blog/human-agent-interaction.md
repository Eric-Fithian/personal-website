---
title: "Human + Agent Interaction: “I ain’t reading all that”"
date: 2026-12-23
summary: The main way we interact with AI is through a back-and-forth chat.
status: published
image: /blog/human-agent-interaction/attention_gap_road_simplified.png
---

<p class="post-note">Note: This was written entirely with my own two hands</p>

<img src="/blog/human-agent-interaction/attention_gap_road_simplified.svg" width="1600" height="900" alt="A robot prints a long page that unrolls like a road. A person's footprints pass a red block of words, where a path leads to a flag, and the person walks on off the edge of the land.">

The main way we interact with AI is through a back-and-forth chat. This setting is collaborative. You typically have some task or goal and aim to achieve that through your interaction with an AI agent or chatbot. **Many goals require some level of collaboration.** Broadly, any interaction that requires more than one prompt is in some way collaborative. Yet, modern AI agents are not optimized for collaboration.

## Issue 1: Optimizing for completion rather than collaboration

While the SSS (Specifics of the Secret Sauce) is locked behind closed doors, there is a general consensus that most of the recent agent advancements have been a product of RL environments. This is the best guess we have based on the latest DeepSeek paper ([DeepSeek-AI, 2026](https://arxiv.org/abs/2609.19969)). The issue is that in these environments, **agents are optimized** to achieve well-specified goals **without human collaboration** ([Shen et al. 2025](https://arxiv.org/abs/2510.25744)). A collaborative training environment with a human is hard to scale.

## Issue 2: Humans have limited attention

I rarely ever read every word that my agent responds with. According to [Brysbaert (2019)](https://doi.org/10.1016/j.jml.2019.104047), the average human reads 238 words per minute. We can use this to estimate the time a user spends reading an agent’s response (using the timestamps on the transcript) (similar to [Nielsen, 2008](https://www.nngroup.com/articles/how-little-do-users-read/)). Across 62,302 Claude Code chat exchanges from [SWE-chat](https://huggingface.co/datasets/SALT-NLP/SWE-chat) ([Baumann et al. 2026](https://arxiv.org/abs/2604.20779)), **16.2% of agent responses were not fully read** (Figure 1, left). This only gets worse as agent response length increases: users skim 13.1% of responses \<300 words compared to 37.7% of 300+ word responses. Among responses that are skimmed, **users skip roughly 30-60% of the agent response**, depending on length (Figure 1, right).

<figure>
  <img src="/blog/human-agent-interaction/missed_message_and_word_share_over_missed_panels_by_length.svg" width="1600" height="760" alt="Figure 1: Longer responses are skimmed more often.">
  <figcaption><strong>Figure 1: Longer responses are skimmed more often.</strong> This figure reports how often users replied too soon to read the whole response (left) and, in those cases, the average share they skipped (right), assuming 238 words per minute. Users are weighted equally, with 95% confidence intervals.</figcaption>
</figure>

Furthermore, **users’ attention budget doesn’t scale with agent response length** (Figure 2). Responses of 300+ words are typically 4.3 times longer than shorter responses, but users only spend 1.5 times as long to respond: a median of 155s versus 101s. We would expect a median response time of 437 seconds if we extrapolate the time per word users spent for \<300 word responses.

<figure>
  <img src="/blog/human-agent-interaction/reply_time_distribution_by_length.svg" width="1600" height="880" alt="Figure 2: Reply time doesn't scale with response length.">
  <figcaption><strong>Figure 2: Reply time doesn't scale with response length.</strong> This figure reports the time until the user's next message for responses under and over 300 words. The dotted curve shows what we'd expect for 300+ word responses if time per word stayed the same. Vertical lines mark medians.</figcaption>
</figure>

The actual reading coverage for these chats is likely lower as this doesn’t account for the time users spend investigating code, thinking, or crafting their own response. **Humans have a limited attention budget, and agents are not optimized for this.**

## Issue 3: Agents don’t know what the user paid attention to

To make things worse, from the agent’s perspective it looks like the user read the whole response ([Shaikh et al. 2024](https://arxiv.org/abs/2311.09144)). They have no reason to think otherwise unless made explicit by the subsequent user responses, which is never guaranteed.

## Implication: Inefficient collaboration

These issues leave us with a situation where:

1. **agents provide a lot of information**, some of which is more important than others
2. users only attend to some of the information and **miss important information**

This results in **inefficient interaction**, manifesting in:

- users ask for **things the agent already did or answered**
- or users make **bad requests** based on incorrect or incomplete information
- the **goal is not achieved as fast** as it could have been ([Liu et al. 2026](https://arxiv.org/abs/2612.11568))
- or the **goal is never achieved** if critical information is never aligned on

## Final Thoughts

There are many uses of AI that are not collaborative, especially as these AI agents become more capable. However, I believe agents will need to collaborate with humans in this back-and-forth style for the near future. I also think **there are many important tasks where collaboration is a requirement**, such as tutoring or even public policy. Collaboration will also be essential for ✨AI alignment✨.

### References

DeepSeek-AI. (2026). DeepSeek-V4.1-Flash: Pushing the limits of KV cache compression. arXiv:2609.19969. [https://arxiv.org/abs/2609.19969](https://arxiv.org/abs/2609.19969)

Shen, S. Z., Chen, V., Gu, K., Ross, A., Ma, Z., Ross, J., Gu, A., Si, C., Chi, W., Peng, A., Shen, J. J., Talwalkar, A., Wu, T., & Sontag, D. (2025). Completion ≠ Collaboration: Scaling collaborative effort with agents. arXiv:2510.25744. [https://arxiv.org/abs/2510.25744](https://arxiv.org/abs/2510.25744)

Brysbaert, M. (2019). How many words do we read per minute? A review and meta-analysis of reading rate. Journal of Memory and Language, 109, 104047. [https://doi.org/10.1016/j.jml.2019.104047](https://doi.org/10.1016/j.jml.2019.104047)

Nielsen, J. (2008). How little do users read? Nielsen Norman Group. [https://www.nngroup.com/articles/how-little-do-users-read/](https://www.nngroup.com/articles/how-little-do-users-read/)

Baumann, J., Padmakumar, V., Li, X., Yang, J., Yang, D., & Koyejo, S. (2026). SWE-chat: Coding agent interactions from real users in the wild. Conference on Language Modeling (COLM 2026). [https://arxiv.org/abs/2604.20779](https://arxiv.org/abs/2604.20779)

Shaikh, O., Gligorić, K., Khetan, A., Gerstgrasser, M., Yang, D., & Jurafsky, D. (2024). Grounding gaps in language model generations. NAACL 2024. [https://arxiv.org/abs/2311.09144](https://arxiv.org/abs/2311.09144)

Liu, Y., Wang, B., Wang, E., Jin, L., Yao, Y., Zhang, Y., Li, X., Liao, J., Ni, Y., Yuan, F., Chen, X., Zheng, Y., & Qiu, X. (2026). What matters right now? Unpacking attention misalignment in multi-turn human-AI interaction. arXiv:2612.11568. [https://arxiv.org/abs/2612.11568](https://arxiv.org/abs/2612.11568)
