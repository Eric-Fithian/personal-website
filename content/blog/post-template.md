---
title: "Post template: every element a post can use"
date: 2026-12-23
summary: A draft that shows each supported block. It appears in the dev server only and is never published.
status: draft
---

Opening paragraph with **bold**, *italic*, `inline code`, a [link](https://ericfithian.com), and inline math $\mathbb{E}[r_t \mid s_t]$.

## Section heading

- Bulleted item
  - Nested item
- Another item

1. Numbered item
2. Second item

### Subsection heading

> A quotation.

<aside class="callout">

💡 A callout. Markdown works inside it when blank lines surround the content.

</aside>

<details>
<summary>A toggle</summary>

Hidden content.

</details>

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{T} \gamma^t r_t\right]
$$

```python
def discounted_return(rewards, gamma):
    return sum(gamma**t * r for t, r in enumerate(rewards))
```

| Method | Score |
| ------ | ----: |
| Baseline | 0.41 |
| Ours | 0.57 |

<figure>
  <img src="/blog/post-template/figure.svg" alt="Placeholder chart with three rising bars">
  <figcaption>A figure with a caption.</figcaption>
</figure>

---

Closing paragraph.
