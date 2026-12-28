import "./App.css";
import headshotImage from "./assets/headshot.jpg";
import uchicagoLogo from "./assets/logos/uchicago.svg";
import cuBoulderLogo from "./assets/logos/cu-boulder.svg";
import openaiLogo from "./assets/logos/openai.svg";
import CartPole from "./CartPole.jsx";
import FeedbackLink from "./FeedbackLink.jsx";
import IconLink from "./IconLink.jsx";
import InkArrow from "./InkArrow.jsx";
import Publications from "./Publications.jsx";

function App() {

  return (
    <>
      <header className="site-header">
        <nav className="site-tabs">
          <a className="site-name" href="/">Eric Fithian</a>
          <a href="/" aria-current="page">Home<span className="tab-indicator"></span></a>
          <a href="/blog/">Writing</a>
        </nav>
      </header>
      <main className="container">
        <InkArrow />
        <div className="header">
          <img className="headshot" src={headshotImage} alt="Eric Fithian" />
          <div className="header-info">
            <h1>Eric Fithian</h1>
            <div className="role">Research Professional / Predoctoral Fellow</div>
            <div className="affiliation">University of Chicago</div>
            <div className="email">efithian (at) uchicago (dot) edu</div>
            <div className="links">
              <IconLink icon="pdf" href="/cv/cv.pdf">CV</IconLink>
              <IconLink icon="github" href="https://github.com/Eric-Fithian">GitHub</IconLink>
              <IconLink icon="scholar" href="https://scholar.google.com/citations?user=elXzya4AAAAJ&hl=en">Scholar</IconLink>
              <FeedbackLink />
            </div>
          </div>
        </div>

        <section>
          <h2>About</h2>
          <p>
            I&apos;m a predoctoral fellow at the University of Chicago. I graduated from CU Boulder in 2025 with a B.S. in Computer Science (<em>summa cum laude</em>, 4.0 GPA, graduated one year early). My work spans post-training, NLP, computer vision, and agentic AI.
          </p>
        </section>

        {/*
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
        */}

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

        <Publications />

        <section>
          <h2>Collaborations</h2>
          <div className="sub-label">Current</div>
          <ul className="plain-list">
            <li><img className="school-logo" src={uchicagoLogo} alt="University of Chicago" title="University of Chicago" /><span className="prof">Prof. <a href="https://sjabbour.github.io/" target="_blank" rel="noopener noreferrer">Sarah Jabbour</a></span> — Foundation models for chest X-rays</li>
            <li><img className="school-logo" src={openaiLogo} alt="OpenAI" title="OpenAI" /><img className="school-logo" src={uchicagoLogo} alt="University of Chicago" title="University of Chicago" /><span className="prof">Prof. <a href="https://suproteem.is/" target="_blank" rel="noopener noreferrer">Suproteem Sarkar</a></span> — LLM post-training</li>
            <li><img className="school-logo" src={uchicagoLogo} alt="University of Chicago" title="University of Chicago" /><span className="prof">Prof. <a href="https://xyhan.me/" target="_blank" rel="noopener noreferrer">X.Y. Han</a></span> — LLM post-training &amp; surgical AI</li>
            <li><img className="school-logo" src={uchicagoLogo} alt="University of Chicago" title="University of Chicago" /><span className="prof">Prof. <a href="https://faculty.chicagobooth.edu/rad-niazadeh" target="_blank" rel="noopener noreferrer">Rad Niazadeh</a></span> — Using LLMs to solve open problems in mathematics of operations research at scale</li>
          </ul>

          <div className="sub-label">Past</div>
          <ul className="plain-list">
            <li><img className="school-logo" src={uchicagoLogo} alt="University of Chicago" title="University of Chicago" /><span className="prof">Prof. <a href="https://jacob-conway.com/" target="_blank" rel="noopener noreferrer">Jacob Conway</a></span> — NLP pipelines across 11M news documents to study journalist political ideology ·{" "}
              <IconLink icon="pdf" href="https://jacob-conway.com/pdfs/journalist_ideology.pdf">Paper</IconLink></li>
            <li><img className="school-logo" src={uchicagoLogo} alt="University of Chicago" title="University of Chicago" /><span className="prof">Prof. <a href="https://giovannicompiani.com/" target="_blank" rel="noopener noreferrer">Giovanni Compiani</a></span> — Pretrained embedding models for consumer choice models ·{" "}
              <IconLink icon="pdf" href="https://giovannicompiani.com/documents/demand-estimation-with-text-and-images.pdf">Paper</IconLink></li>
            <li><img className="school-logo" src={cuBoulderLogo} alt="University of Colorado Boulder" title="University of Colorado Boulder" /><span className="prof">Prof. <a href="https://www.colorado.edu/cs/theodora-chaspari" target="_blank" rel="noopener noreferrer">Theodora Chaspari</a></span> — Multimodal hirability prediction; first-authored ICMI 2025 paper</li>
          </ul>
        </section>

        <section>
          <h2>Software</h2>
          <p>
            <strong>DELM</strong> — Python toolkit for reproducible, scalable LLM-based structured data extraction.<br />
            <span className="software-links">
              <IconLink icon="github" href="https://github.com/Center-for-Applied-AI/delm">GitHub</IconLink>
              <IconLink icon="pypi" href="https://pypi.org/project/delm/">PyPI</IconLink>
              <IconLink icon="docs" href="https://center-for-applied-ai.github.io/delm/">Docs</IconLink>
              <IconLink icon="pdf" href="https://arxiv.org/abs/2509.20617">Paper</IconLink>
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
