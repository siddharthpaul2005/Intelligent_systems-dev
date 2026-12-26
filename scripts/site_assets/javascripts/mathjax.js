window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex",
  },
};

// Re-typeset on Material's instant navigation.
document$.subscribe(() => {
  MathJax.startup.output.clearCache();
  MathJax.typesetClear();
  MathJax.texReset();
  MathJax.typesetPromise();
});

// Revision bank: random question + collapse all.
document$.subscribe(() => {
  const rnd = document.getElementById("rev-random");
  const col = document.getElementById("rev-collapse");
  if (!rnd) return;
  const items = () => Array.from(document.querySelectorAll("details.question"));
  rnd.onclick = () => {
    const qs = items();
    if (!qs.length) return;
    qs.forEach((d) => { d.open = false; d.classList.remove("rev-pick"); });
    const q = qs[Math.floor(Math.random() * qs.length)];
    q.classList.add("rev-pick");
    q.scrollIntoView({ behavior: "smooth", block: "center" });
  };
  col.onclick = () => items().forEach((d) => { d.open = false; d.classList.remove("rev-pick"); });
});
