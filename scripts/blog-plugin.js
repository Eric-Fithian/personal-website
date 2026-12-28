import { mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { basename, resolve } from "node:path";
import { katex } from "@mdit/plugin-katex";
import hljs from "highlight.js";
import MarkdownIt from "markdown-it";
import { parse } from "yaml";

const CONTENT_DIR = "content/blog";
const OUTPUT_DIR = "blog";
const SITE_URL = "https://ericfithian.com";
// Average adult silent reading speed (Brysbaert, 2019).
const WORDS_PER_MINUTE = 238;

// Captures the YAML between the opening and closing "---" lines, then the Markdown body after them.
const FRONTMATTER = /^---\n([\s\S]*?)\n---\n([\s\S]*)$/;
// Matches a lowercase kebab-case slug such as "reward-horizon-notes".
const STATUSES = ["published", "unlisted", "draft"];
const SLUG = /^[a-z0-9]+(-[a-z0-9]+)*$/;
// Matches an ISO calendar date such as "2026-12-23".
const ISO_DATE = /^\d{4}-\d{2}-\d{2}$/;
// Matches KaTeX's hidden MathML copy of an equation, which would otherwise be counted twice, or any HTML tag.
const NOT_PROSE = /<math[\s\S]*?<\/math>|<[^>]*>/g;
// Matches a run of non-whitespace characters, counted as one word.
const WORD = /\S+/g;

const markdown = new MarkdownIt({
  html: true,
  linkify: true,
  highlight: (code, language) =>
    language ? `<pre><code class="hljs">${hljs.highlight(code, { language }).value}</code></pre>` : "",
}).use(katex, { throwOnError: true });

const escapeHtml = markdown.utils.escapeHtml;

const readingMinutes = (html) => Math.round((html.replace(NOT_PROSE, "").match(WORD)?.length ?? 0) / WORDS_PER_MINUTE);

// Marks links whose text is the address itself, so that only those may wrap mid-word.
markdown.renderer.rules.link_open = (tokens, index, options, _, self) => {
  if (tokens[index + 1].content === tokens[index].attrGet("href")) tokens[index].attrJoin("class", "bare-url");
  return self.renderToken(tokens, index, options);
};

function readPost(file) {
  const slug = basename(file, ".md");
  if (!SLUG.test(slug)) throw new Error(`${file}: filename must be a kebab-case slug`);
  const match = readFileSync(`${CONTENT_DIR}/${file}`, "utf8").match(FRONTMATTER);
  if (!match) throw new Error(`${file}: missing frontmatter block`);
  const { title, date, summary, status, image, ...unknown } = parse(match[1]);
  if (!title) throw new Error(`${file}: frontmatter needs a title`);
  if (!ISO_DATE.test(date) || Number.isNaN(Date.parse(date))) throw new Error(`${file}: date must be YYYY-MM-DD`);
  if (!summary) throw new Error(`${file}: frontmatter needs a summary`);
  if (!STATUSES.includes(status)) throw new Error(`${file}: status must be one of ${STATUSES.join(", ")}`);
  if (Object.keys(unknown).length) throw new Error(`${file}: unknown frontmatter keys ${Object.keys(unknown)}`);
  const body = markdown.render(match[2]);
  return { slug, title, date, summary, status, image, body, minutes: readingMinutes(body) };
}

const formatDate = (date) =>
  new Date(date).toLocaleDateString("en-US", { month: "long", day: "numeric", year: "numeric", timeZone: "UTC" });

const postMeta = ({ date, minutes, status }) =>
  `<div class="post-date"><time datetime="${date}">${formatDate(date)}</time> · ${minutes} min read${status === "draft" ? " · Draft" : ""}</div>`;

const socialImage = (path) => `
    <meta property="og:image" content="${SITE_URL}${escapeHtml(path)}" />
    <meta name="twitter:card" content="summary_large_image" />`;

const page = ({ title, description, content, noindex, image }) => `<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>${escapeHtml(title)}</title>
    <link rel="icon" type="image/png" href="/favicon.png" />
    <link rel="icon" type="image/svg+xml" href="/favicon.svg" />
    <link rel="apple-touch-icon" href="/favicon.png" />
    <meta name="description" content="${escapeHtml(description)}" />${noindex ? '\n    <meta name="robots" content="noindex" />' : ""}
    <meta property="og:title" content="${escapeHtml(title)}" />
    <meta property="og:description" content="${escapeHtml(description)}" />${image ? socialImage(image) : ""}
    <link rel="stylesheet" href="/src/index.css" />
    <link rel="stylesheet" href="/src/App.css" />
    <link rel="stylesheet" href="/src/blog.css" />
  </head>
  <body class="blog-page">
    <header class="site-header">
      <nav class="site-tabs">
        <a class="site-name" href="/">Eric Fithian</a>
        <a href="/">Home</a>
        <a href="/blog/" aria-current="page">Writing<span class="tab-indicator"></span></a>
      </nav>
    </header>
    <main class="container">
${content}
      <div class="footer">Eric Fithian · Chicago, IL</div>
    </main>
    <div id="cartpole"></div>
    <script type="module" src="/src/cartpole-footer.jsx"></script>
  </body>
</html>
`;

const indexPage = (posts) =>
  page({
    title: "Writing · Eric Fithian",
    description: "Writing by Eric Fithian",
    content: `<h1 class="blog-title">Writing</h1>
${
  posts.length
    ? `<ul class="post-list">${posts
        .map(
          (post) => `<li><a class="post-card" href="/blog/${post.slug}/">
${post.image ? `<img class="post-thumbnail" src="${escapeHtml(post.image)}" alt="" />` : ""}
<div>${postMeta(post)}
<span class="post-list-title">${escapeHtml(post.title)}</span></div></a></li>`,
        )
        .join("\n")}</ul>`
    : `<p class="post-empty">No posts yet.</p>`
}`,
  });

const postPage = (post) =>
  page({
    title: `${post.title} · Eric Fithian`,
    description: post.summary,
    noindex: post.status === "unlisted",
    image: post.image,
    content: `<article class="post">
<a class="back-link" href="/blog/" aria-label="Back to all posts" title="All posts"><svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M19 12H5M11 18l-6-6 6-6" /></svg></a>
<h1 class="blog-title">${escapeHtml(post.title)}</h1>
${postMeta(post)}
<div class="post-body">
${post.body}
</div>
</article>`,
  });

const readPosts = (includeDrafts) =>
  readdirSync(CONTENT_DIR)
    .filter((file) => file.endsWith(".md"))
    .map(readPost)
    .filter((post) => includeDrafts || post.status !== "draft")
    .sort((a, b) => b.date.localeCompare(a.date) || a.slug.localeCompare(b.slug));

// Writes real HTML files so that Vite serves and bundles each post like any other page.
function generate(includeDrafts) {
  const posts = readPosts(includeDrafts);
  rmSync(OUTPUT_DIR, { recursive: true, force: true });
  mkdirSync(OUTPUT_DIR);
  writeFileSync(`${OUTPUT_DIR}/index.html`, indexPage(posts.filter((post) => post.status !== "unlisted")));
  for (const post of posts) {
    mkdirSync(`${OUTPUT_DIR}/${post.slug}`);
    writeFileSync(`${OUTPUT_DIR}/${post.slug}/index.html`, postPage(post));
  }

  return [`${OUTPUT_DIR}/index.html`, ...posts.map((post) => `${OUTPUT_DIR}/${post.slug}/index.html`)];
}

export default function blog() {
  let includeDrafts;
  return {
    name: "blog",
    config(_, { command }) {
      includeDrafts = command === "serve";
      const pages = generate(includeDrafts);
      return { appType: "mpa", build: { rollupOptions: { input: ["index.html", ...pages] } } };
    },
    // Module scripts do not block the first frame by default, which would give the transition a blank homepage.
    transformIndexHtml: {
      order: "post",
      handler: (html) => html.replaceAll('<script type="module"', '<script type="module" blocking="render"'),
    },
    configureServer(server) {
      server.watcher.add(resolve(CONTENT_DIR));
    },
    hotUpdate({ file }) {
      if (this.environment.name !== "client" || !file.startsWith(resolve(CONTENT_DIR))) return;
      generate(includeDrafts);
      this.environment.hot.send({ type: "full-reload" });
      return [];
    },
  };
}
