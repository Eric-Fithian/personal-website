import { useId, useState } from "react";
import abstracts from "./abstracts.js";
import IconLink from "./IconLink.jsx";

const PEOPLE = {
  "Suproteem K. Sarkar": "https://suproteem.is/",
  "Kirill Skobelev": "https://www.skobelev.me/",
  "X.Y. Han": "https://xyhan.me/",
  "Theodora Chaspari": "https://www.colorado.edu/cs/theodora-chaspari",
  "Rad Niazadeh": "https://faculty.chicagobooth.edu/rad-niazadeh",
  "Pranav Nuti": "https://pranavnuti.com/",
  "Yegor Baranovski": "https://yegorbaranovski.com/",
  "Margaux Masson-Forsythe": "https://margauxmasson.com/",
  "Daniel A. Donoho": "https://developingbrainresearchlab.org/danielad-bio/",
  "Jiechen Zhang": "https://uovou.me/",
  "Michael Cho": "https://mycho2003.github.io/",
};

const PRETRAIN_WORKSHOP = ["Transitioning from Pre-Training to Post-Training", "https://pretrain2posttrain.github.io/"];

// Dark chips are accepted conference papers; light ones are everything else.
const PUBLICATIONS = {
  Published: [
    {
      title: "The Reward Horizon Problem: Learning From Delayed Feedback",
      authors: ["Eric Fithian", "Suproteem K. Sarkar"],
      figure: "rh",
      alt: "Cumulative rate of corrected pull requests rising from one day to one year after merge",
      venues: [
        { name: "ICLR 2027", accepted: true },
        { name: "NeurIPS 2026 Workshop", note: "Poster presented at", event: ["TAE: Can We Trust AI Evaluation?", "https://tai-eval.github.io/"] },
      ],
      links: [["pdf", "Paper", "/papers/The_Reward_Horizon_Problem.pdf"]],
    },
    {
      title: "Don't Repeat Yourself: Self-Supervised Fine-Tuning for Coverage",
      authors: ["Eric Fithian", "Kirill Skobelev", "X.Y. Han"],
      figure: "dry",
      alt: "A base model samples one kind of solution; after DRY-SFT it samples many",
      venues: [
        { name: "ICLR 2027", accepted: true },
        { name: "NeurIPS 2026 Workshop", note: "Poster presented at", event: PRETRAIN_WORKSHOP },
      ],
      links: [["arxiv", "arXiv", "https://arxiv.org/abs/2609.31688"]],
    },
    {
      title: "Leveraging Pre-Trained Transformers and Facial Embeddings for Multimodal Hirability Prediction in Job Interviews",
      authors: ["Eric Fithian", "Theodora Chaspari"],
      figure: "icmi",
      alt: "Audio, face and text signals from a job interview combined into a hiring prediction",
      venues: [{ name: "ACM ICMI 2025", accepted: true, note: "Poster presented in Canberra, Australia" }],
      links: [["pdf", "Paper", "https://doi.org/10.1145/3716553.3750757"]],
    },
  ],
  Working: [
    {
      title: "Fine-Tuning Fixes Mode Collapse and Over-Dispersion in LLMs",
      authors: ["Kirill Skobelev", "Eric Fithian", "X.Y. Han"],
      figure: "mc",
      alt: "Diversity ratios converging to the calibrated value of one as fine-tuning examples increase",
      venues: [
        { name: "arXiv Preprint 2026", },
        { name: "NeurIPS 2026 Workshop", note: "Poster presented at", event: PRETRAIN_WORKSHOP },
      ],
      links: [["arxiv", "arXiv", "https://arxiv.org/abs/2609.16454"]],
    },
    {
      title: "Close Encounters of the Fourth Kind: A Journey into Solving Mathematical Problems in Operations Research with AI",
      authors: ["Rad Niazadeh", "Pranav Nuti", "Eric Fithian", "Pete Westbrook", "Jiechen Zhang", "Michael Cho"],
      figure: "or",
      alt: "Verifier scores of four model runs on 27 open problems, above which were solved or partially solved",
      venues: [
        { name: "Technical Note 2026", },
        { name: "STOC 2026 Workshop", note: "Poster at", event: ["Can AI do Theory? (TheoryFest)", "https://pritishkamath.github.io/ai-tcs-stoc-2026/#posters"] },
        { name: "EC 2026 Workshop", note: "Presented at", event: ["AI-Driven Research in EconCS", "https://sites.google.com/view/aieconcs26/"] },
      ],
      links: [
        ["website", "Website", "https://ai-in-math-or.github.io/open-problems-in-or/"],
        ["pdf", "Paper", "https://faculty.chicagobooth.edu/-/media/faculty/rad-niazadeh/solving-open-problems-in-operations-reserach-using-ai.pdf"],
        ["poster", "Poster", "/papers/Solving_Open_Problems_in_Operations_Research_using_AI_poster.pdf"],
      ],
    },
    {
      title: "A Comparative Study in Surgical AI: Potential and Limitations of Data, Compute, and Scaling",
      authors: ["Kirill Skobelev", "Eric Fithian", "Yegor Baranovski", "Jack Cook", "Sandeep Angara", "Shauna Otto", "Zhuang-Fang Yi", "John Zhu", "Neeraj Mainkar", "Margaux Masson-Forsythe", "Daniel A. Donoho", "X.Y. Han"],
      figure: "surg",
      alt: "Surgical tool detection accuracy: fine-tuned YOLO 55%, fine-tuned Gemma 51%, best zero-shot model 15%",
      venues: [
        { name: "arXiv & medRxiv Preprint 2026", },
        { name: "NeurIPS 2026 Workshop", note: "Poster presented at", event: ["GenAI for Health", "https://genai4health.github.io/2026-NeurIPS/"] },
        { name: "Under Review at NEJM AI", },
      ],
      links: [
        ["arxiv", "arXiv", "https://arxiv.org/abs/2603.27341"],
        ["pdf", "medRxiv", "https://www.medrxiv.org/content/10.64898/2026.03.26.26349455v2"],
        ["docs", "Booth Review", "https://www.chicagobooth.edu/review/why-ai-still-struggles-or"],
      ],
    },
  ],
};

function Author({ name }) {
  if (name === "Eric Fithian") return <strong>{name}</strong>;
  if (!PEOPLE[name]) return name;
  return <a href={PEOPLE[name]} target="_blank" rel="noopener noreferrer">{name}</a>;
}

function Venues({ venues }) {
  return (
    <div className="pub-venues">
      <div className="venue-badges">
        {venues.map(({ name, accepted }) => (
          <span key={name} className={`venue-badge${accepted ? " venue-accepted" : ""}`}>{name}</span>
        ))}
      </div>
      {venues.filter(({ note }) => note).map(({ name, note, event }) => (
        <div key={name}>
          {note}
          {event && <> <a href={event[1]} target="_blank" rel="noopener noreferrer">{event[0]}</a></>}
        </div>
      ))}
    </div>
  );
}

function Publication({ title, authors, figure, alt, venues, links }) {
  const [, , primaryHref] = links[0];
  const [open, setOpen] = useState(false);
  const abstractId = useId();
  return (
    <article className="pub-entry">
      <a className="pub-figure" href={primaryHref} target="_blank" rel="noopener noreferrer">
        <img src={`/papers/figures/${figure}.png`} alt={alt} />
      </a>
      <div>
        <div className="pub-title">{title}</div>
        <div className="pub-authors">
          {authors.map((name, i) => (
            <span key={name}>{i > 0 && ", "}<Author name={name} /></span>
          ))}
        </div>
        <Venues venues={venues} />
        <div className="pub-links">
          {links.map(([icon, label, href]) => <IconLink key={label} icon={icon} href={href}>{label}</IconLink>)}
          <button type="button" className="abstract-toggle" aria-expanded={open} aria-controls={abstractId} onClick={() => setOpen(!open)}>
            Abstract
          </button>
        </div>
        <div id={abstractId} className="pub-abstract" hidden={!open}>
          {abstracts[figure].map((paragraph) => <p key={paragraph}>{paragraph}</p>)}
        </div>
      </div>
    </article>
  );
}

function Publications() {
  return (
    <section>
      <h2>Papers</h2>
      {Object.entries(PUBLICATIONS).map(([group, papers]) => (
        <div key={group} className="pub-group">
          <div className="sub-label">{group}</div>
          {papers.map((paper) => <Publication key={paper.title} {...paper} />)}
        </div>
      ))}
    </section>
  );
}

export default Publications;
