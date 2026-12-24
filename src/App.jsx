import "./App.css";
import headshotImage from "./assets/headshot.jpg";
import uchicagoLogo from "./assets/logos/uchicago.svg";
import cuBoulderLogo from "./assets/logos/cu-boulder.svg";
import openaiLogo from "./assets/logos/openai.svg";
import CartPole from "./CartPole.jsx";

function App() {

  return (
    <>
      <header className="site-header">
        <nav className="site-tabs">
          <a className="site-name" href="/">Eric Fithian</a>
          <a href="/" aria-current="page">Home<span className="tab-indicator"></span></a>
          <a href="/blog/">Blog</a>
        </nav>
      </header>
      <main className="container">
        <div className="header">
          <img className="headshot" src={headshotImage} alt="Eric Fithian" />
          <div className="header-info">
            <h1>Eric Fithian</h1>
            <div className="role">Research Professional / Predoctoral Fellow</div>
            <div className="affiliation">University of Chicago</div>
            <div className="links">
              <a href="mailto:efithian@uchicago.edu" target="_blank" rel="noopener noreferrer">Email</a>
              <a href="/cv/cv.pdf" target="_blank" rel="noopener noreferrer">CV</a>
              <a href="https://github.com/Eric-Fithian" target="_blank" rel="noopener noreferrer">GitHub</a>
              <a href="https://scholar.google.com/citations?user=elXzya4AAAAJ&hl=en" target="_blank" rel="noopener noreferrer">Scholar</a>
            </div>
          </div>
        </div>

        <section>
          <h2>About</h2>
          <p>
            I&apos;m a predoctoral fellow at the University of Chicago. I graduated from CU Boulder in 2025 with a B.S. in Computer Science (<em>summa cum laude</em>, 4.0 GPA, graduated one year early). My work spans post-training, NLP, computer vision, and agentic AI.
          </p>
        </section>

        <section>
          <h2>
            What I&apos;m reading about <span className="inline-muted">October 2026</span>
          </h2>
          <ul className="plain-list">
            <li>Long horizon post-training</li>
            <li>LLM exploration and output diversity</li>
            <li>Latent reasoning in LLMs</li>
          </ul>
        </section>

        <section>
          <h2>News</h2>
          <ul className="plain-list">
            <li>
              <span className="news-date">Dec 2026</span>
              Two papers accepted to ICLR 2027: <em>The Reward Horizon Problem</em> and <em>Don&apos;t Repeat Yourself</em>!
            </li>
            <li>
              <span className="news-date">Dec 2026</span>
              Traveling to NeurIPS 2026 in Sydney to present four workshop posters!
            </li>
          </ul>
        </section>

        <section>
          <h2>Papers</h2>
          <div className="sub-label">Published</div>
          <div className="pub-entry">
            <div className="pub-title">The Reward Horizon Problem: Learning From Delayed Feedback</div>
            <div className="pub-authors"><strong>Eric Fithian</strong>, <a href="https://suproteem.is/" target="_blank" rel="noopener noreferrer">Suproteem K. Sarkar</a></div>
            <div className="pub-meta">
              Accepted to ICLR 2027 · Poster at{" "}
              <a href="https://tai-eval.github.io/" target="_blank" rel="noopener noreferrer">TAE: Can We Trust AI Evaluation? (NeurIPS 2026 workshop)</a>
            </div>
            <div className="pub-links">
              <a href="/papers/The_Reward_Horizon_Problem.pdf" target="_blank" rel="noopener noreferrer">Paper</a>
            </div>
          </div>

          <div className="pub-entry">
            <div className="pub-title">Don&apos;t Repeat Yourself: Self-Supervised Fine-Tuning for Coverage</div>
            <div className="pub-authors"><strong>Eric Fithian</strong>, <a href="https://www.skobelev.me/" target="_blank" rel="noopener noreferrer">Kirill Skobelev</a>, <a href="https://xyhan.me/" target="_blank" rel="noopener noreferrer">X.Y. Han</a></div>
            <div className="pub-meta">
              Accepted to ICLR 2027 · Poster at{" "}
              <a href="https://pretrain2posttrain.github.io/" target="_blank" rel="noopener noreferrer">Transitioning from Pre-Training to Post-Training (NeurIPS 2026 workshop)</a>
            </div>
            <div className="pub-links">
              <a href="https://arxiv.org/abs/2609.31688" target="_blank" rel="noopener noreferrer">arXiv</a>
            </div>
          </div>

          <div className="pub-entry">
            <div className="pub-title">Leveraging Pre-Trained Transformers and Facial Embeddings for Multimodal Hirability Prediction in Job Interviews</div>
            <div className="pub-authors"><strong>Eric Fithian</strong>, <a href="https://www.colorado.edu/cs/theodora-chaspari" target="_blank" rel="noopener noreferrer">Theodora Chaspari</a></div>
            <div className="pub-meta">ACM ICMI 2025 · Poster presented in Canberra, Australia</div>
            <div className="pub-links"><a href="https://doi.org/10.1145/3716553.3750757" target="_blank" rel="noopener noreferrer">Paper</a></div>
          </div>

          <div className="sub-label">Working</div>
          <div className="pub-entry">
            <div className="pub-title">Fine-Tuning Fixes Mode Collapse and Over-Dispersion in LLMs</div>
            <div className="pub-authors"><a href="https://www.skobelev.me/" target="_blank" rel="noopener noreferrer">Kirill Skobelev</a>, <strong>Eric Fithian</strong>, <a href="https://xyhan.me/" target="_blank" rel="noopener noreferrer">X.Y. Han</a></div>
            <div className="pub-meta">
              arXiv preprint, 2026 · Presented at{" "}
              <a href="https://pretrain2posttrain.github.io/" target="_blank" rel="noopener noreferrer">Transitioning from Pre-Training to Post-Training (NeurIPS 2026 workshop)</a>
            </div>
            <div className="pub-links">
              <a href="https://arxiv.org/abs/2609.16454" target="_blank" rel="noopener noreferrer">arXiv</a>
            </div>
          </div>

          <div className="pub-entry">
            <div className="pub-title">Close Encounters of the Fourth Kind: A Journey into Solving Mathematical Problems in Operations Research with AI</div>
            <div className="pub-authors"><a href="https://faculty.chicagobooth.edu/rad-niazadeh" target="_blank" rel="noopener noreferrer">Rad Niazadeh</a>, <a href="https://pranavnuti.com/" target="_blank" rel="noopener noreferrer">Pranav Nuti</a>, <strong>Eric Fithian</strong>, Pete Westbrook, Jiechen Zhang, Michael Cho</div>
            <div className="pub-meta">
              Technical note, 2026 ·{" "}
              <a href="/papers/Solving_Open_Problems_in_Operations_Research_using_AI_poster.pdf" target="_blank" rel="noopener noreferrer">Poster</a>
              {" "}at{" "}
              <a href="https://pritishkamath.github.io/ai-tcs-stoc-2026/#posters" target="_blank" rel="noopener noreferrer">Can AI do Theory? (STOC TheoryFest 2026)</a>
              {" "}· Presented at{" "}
              <a href="https://sites.google.com/view/aieconcs26/" target="_blank" rel="noopener noreferrer">AI-Driven Research in EconCS (EC 2026)</a>
            </div>
            <div className="pub-links">
              <a href="https://ai-in-math-or.github.io/open-problems-in-or/" target="_blank" rel="noopener noreferrer">Website</a>
              <a href="https://faculty.chicagobooth.edu/-/media/faculty/rad-niazadeh/solving-open-problems-in-operations-reserach-using-ai.pdf" target="_blank" rel="noopener noreferrer">Paper</a>
            </div>
          </div>

          <div className="pub-entry">
            <div className="pub-title">A Comparative Study in Surgical AI: Potential and Limitations of Data, Compute, and Scaling</div>
            <div className="pub-authors">
              <a href="https://www.skobelev.me/" target="_blank" rel="noopener noreferrer">Kirill Skobelev</a>, <strong>Eric Fithian</strong>, <a href="https://yegorbaranovski.com/" target="_blank" rel="noopener noreferrer">Yegor Baranovski</a>, Jack Cook, Sandeep Angara, Shauna Otto, Zhuang-Fang Yi, John Zhu, Neeraj Mainkar, <a href="https://margauxmasson.com/" target="_blank" rel="noopener noreferrer">Margaux Masson-Forsythe</a>, <a href="https://developingbrainresearchlab.org/danielad-bio/" target="_blank" rel="noopener noreferrer">Daniel A. Donoho</a>, <a href="https://xyhan.me/" target="_blank" rel="noopener noreferrer">X.Y. Han</a>
            </div>
            <div className="pub-meta">
              arXiv &amp; medRxiv preprint, 2026 · Presented at{" "}
              <a href="https://genai4health.github.io/2026-NeurIPS/" target="_blank" rel="noopener noreferrer">GenAI for Health (NeurIPS 2026 workshop)</a>
              {" "}· Under review at <em>NEJM AI</em>
            </div>
            <div className="pub-links">
              <a href="https://arxiv.org/abs/2603.27341" target="_blank" rel="noopener noreferrer">arXiv</a>
              <a href="https://www.medrxiv.org/content/10.64898/2026.03.26.26349455v2" target="_blank" rel="noopener noreferrer">medRxiv</a>
            </div>
          </div>
        </section>

        <section>
          <h2>Collaborations</h2>
          <div className="sub-label">Current</div>
          <ul className="plain-list">
            <li><img className="school-logo" src={openaiLogo} alt="OpenAI" title="OpenAI" /><img className="school-logo" src={uchicagoLogo} alt="University of Chicago" title="University of Chicago" /><span className="prof">Prof. <a href="https://suproteem.is/" target="_blank" rel="noopener noreferrer">Suproteem Sarkar</a></span> — LLM post-training</li>
            <li><img className="school-logo" src={uchicagoLogo} alt="University of Chicago" title="University of Chicago" /><span className="prof">Prof. <a href="https://xyhan.me/" target="_blank" rel="noopener noreferrer">X.Y. Han</a></span> — Vision-language models for surgical AI</li>
            <li><img className="school-logo" src={uchicagoLogo} alt="University of Chicago" title="University of Chicago" /><span className="prof">Prof. <a href="https://sjabbour.github.io/" target="_blank" rel="noopener noreferrer">Sarah Jabbour</a></span> — Foundation models for chest X-rays</li>
            <li><img className="school-logo" src={uchicagoLogo} alt="University of Chicago" title="University of Chicago" /><span className="prof">Prof. <a href="https://faculty.chicagobooth.edu/rad-niazadeh" target="_blank" rel="noopener noreferrer">Rad Niazadeh</a></span> — Using LLMs to solve open problems in mathematics of operations research at scale</li>
          </ul>

          <div className="sub-label">Past</div>
          <ul className="plain-list">
            <li><img className="school-logo" src={uchicagoLogo} alt="University of Chicago" title="University of Chicago" /><span className="prof">Prof. <a href="https://jacob-conway.com/" target="_blank" rel="noopener noreferrer">Jacob Conway</a></span> — NLP pipelines across 11M news documents to study journalist political ideology ·{" "}
              <a href="https://jacob-conway.com/pdfs/journalist_ideology.pdf" target="_blank" rel="noopener noreferrer">Paper</a></li>
            <li><img className="school-logo" src={uchicagoLogo} alt="University of Chicago" title="University of Chicago" /><span className="prof">Prof. <a href="https://giovannicompiani.com/" target="_blank" rel="noopener noreferrer">Giovanni Compiani</a></span> — Pretrained embedding models for consumer choice models ·{" "}
              <a href="https://giovannicompiani.com/documents/demand-estimation-with-text-and-images.pdf" target="_blank" rel="noopener noreferrer">Paper</a></li>
            <li><img className="school-logo" src={cuBoulderLogo} alt="University of Colorado Boulder" title="University of Colorado Boulder" /><span className="prof">Prof. <a href="https://www.colorado.edu/cs/theodora-chaspari" target="_blank" rel="noopener noreferrer">Theodora Chaspari</a></span> — Multimodal hirability prediction; first-authored ICMI 2025 paper</li>
          </ul>
        </section>

        <section>
          <h2>Software</h2>
          <p>
            <strong>DELM</strong> — Python toolkit for reproducible, scalable LLM-based structured data extraction.<br />
            <span className="software-links">
              <a href="https://github.com/Center-for-Applied-AI/delm" target="_blank" rel="noopener noreferrer">GitHub</a> &nbsp;
              <a href="https://pypi.org/project/delm/" target="_blank" rel="noopener noreferrer">PyPI</a> &nbsp;
              <a href="https://center-for-applied-ai.github.io/delm/" target="_blank" rel="noopener noreferrer">Docs</a> &nbsp;
              <a href="https://arxiv.org/abs/2509.20617" target="_blank" rel="noopener noreferrer">Paper</a>
            </span>
          </p>
        </section>

        <section>
          <h2>Education &amp; Awards</h2>
          <p>
            <strong>University of Colorado Boulder</strong>, B.S. Computer Science, 2022-2025<br />
            <em>summa cum laude</em>, 4.0 GPA, Dean&apos;s List, graduated one year early
          </p>
          <ul className="plain-list education-list">
            <li><strong>1st Place</strong>, VizWiz VQA Challenge — among ~150 graduate students, as an undergraduate (2025)</li>
            <li><strong>CU Engineering Silver Medal nominee</strong> — one CS senior nominated per year (2025)</li>
            <li><strong>Chancellor&apos;s Recognition Award</strong> — awarded to fewer than 40 CU Boulder undergraduates with all A&apos;s (2025)</li>
          </ul>
        </section>

        <div className="footer">Eric Fithian · Chicago, IL</div>
      </main>

      <CartPole />
    </>
  );
}

export default App;
