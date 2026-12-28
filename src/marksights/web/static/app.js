"use strict";
// The page. It asks the server for one company and draws it.
// Text from reports and news is always set with textContent, never as HTML.

const $ = (id) => document.getElementById(id);

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((child) => child != null));
  return node;
}

const money = (x) => x.toLocaleString("en-US", { style: "currency", currency: "USD" });
const percent = (x, digits = 0) => `${(x * 100).toFixed(digits)}%`;
const signed = (x, digits = 0) => (x >= 0 ? "+" : "−") + percent(Math.abs(x), digits);
const compact = (x) => x.toLocaleString("en-US", { notation: "compact", maximumFractionDigits: 1 });
// A plain date like 2026-12-28 is a day, not a moment, so read and show it as UTC.
const day = (iso) =>
  new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });

async function ask(path) {
  const answer = await fetch(`/api/${path}`);
  if (!answer.ok) {
    const body = await answer.json().catch(() => ({}));
    throw new Error(body.detail || "The server had a problem. Its window says more.");
  }
  return answer.json();
}

// --- chart -------------------------------------------------------------------

const RANGES = ["MTD", "1M", "QTD", "3M", "6M", "YTD", "1Y", "3Y", "5Y", "10Y"];
let chart, line, closes = [], range = "1Y", targetLines = [], targets = [];

const colour = (name) => {
  // light-dark() must be resolved before a canvas can use it.
  const probe = el("i", { style: `color:var(${name})` });
  document.body.append(probe);
  const value = getComputedStyle(probe).color;
  probe.remove();
  return value;
};

function chartColours() {
  chart.applyOptions({
    layout: { background: { color: colour("--panel") }, textColor: colour("--soft"), fontSize: 13 },
    grid: { vertLines: { visible: false }, horzLines: { color: colour("--line") } },
  });
  line.applyOptions({ color: colour("--buy") });
  drawTargets();
}

function makeChart() {
  chart = LightweightCharts.createChart($("chart"), {
    autoSize: true,
    rightPriceScale: { borderVisible: false },
    timeScale: { borderVisible: false },
    handleScale: false,
    handleScroll: false,
  });
  line = chart.addSeries(LightweightCharts.LineSeries, {
    lineWidth: 2,
    priceLineVisible: false,
    // Make room for the price targets, which can be far from the price.
    autoscaleInfoProvider: (original) => {
      const info = original();
      if (info && targets.length) {
        const values = targets.map((t) => t.value);
        info.priceRange.minValue = Math.min(info.priceRange.minValue, ...values);
        info.priceRange.maxValue = Math.max(info.priceRange.maxValue, ...values);
      }
      return info;
    },
  });
  chartColours();
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", chartColours);
}

function startOf(name, last) {
  const date = new Date(last);
  const [year, month] = [date.getUTCFullYear(), date.getUTCMonth()];
  if (name === "MTD") return new Date(Date.UTC(year, month, 0));
  if (name === "QTD") return new Date(Date.UTC(year, month - (month % 3), 0));
  if (name === "YTD") return new Date(Date.UTC(year, 0, 0));
  const count = parseInt(name, 10);
  const back = name.endsWith("Y") ? count * 12 : count;
  // 31 March minus a month is 28 February, not 3 March.
  const lastDay = new Date(Date.UTC(year, month - back + 1, 0)).getUTCDate();
  return new Date(Date.UTC(year, month - back, Math.min(date.getUTCDate(), lastDay)));
}

function drawRange() {
  for (const button of $("ranges").children) button.setAttribute("aria-pressed", button.textContent === range);
  if (!closes.length) return;
  const from = startOf(range, closes.at(-1)[0]).toISOString().slice(0, 10);
  // Start from the last close on or before the first day, so the change is right.
  const first = Math.max(0, closes.findLastIndex(([date]) => date <= from));
  const shown = closes.slice(first);
  line.setData(shown.map(([time, value]) => ({ time, value })));
  chart.timeScale().fitContent();
  const change = shown.at(-1)[1] / shown[0][1] - 1;
  $("range-change").textContent = `${signed(change, 1)} since ${day(shown[0][0])}`;
}

function drawTargets() {
  for (const old of targetLines) line.removePriceLine(old);
  targetLines = targets.map((t) =>
    line.createPriceLine({
      price: t.value,
      color: colour("--target"),
      lineWidth: 2,
      lineStyle: LightweightCharts.LineStyle.Dashed,
      title: `${t.broker} target`,
    }),
  );
}

// --- panels ------------------------------------------------------------------

function showFacts(price, facts) {
  const rows = [
    ["Market value", facts?.market_value && `$${compact(facts.market_value)}`],
    ["Price to earnings", facts?.price_to_earnings && facts.price_to_earnings.toFixed(1)],
    ["Sales growth", facts?.sales_growth != null && signed(facts.sales_growth)],
    ["Operating margin", facts?.operating_margin != null && percent(facts.operating_margin)],
    ["3-month total return", price?.return_3m != null && signed(price.return_3m, 1)],
    ["1-year total return", price?.return_1y != null && signed(price.return_1y, 1)],
    ["Volume", price?.volume && compact(price.volume)],
  ];
  $("facts").replaceChildren(
    ...rows.filter(([, value]) => value).map(([name, value]) =>
      el("div", {}, el("dt", { textContent: name }), el("dd", { textContent: value })),
    ),
  );
}

function showModel(answer) {
  const box = $("model");
  if (answer.status === "thinking") {
    box.replaceChildren(el("p", { className: "soft", textContent: "Working out the whole index. The first time takes a minute or two." }));
    return;
  }
  const model = answer.model;
  if (!model) {
    box.replaceChildren(el("p", { className: "soft", textContent: answer.problem }));
    return;
  }
  const chance = (what, own, usual) =>
    el("li", {}, `${what}: `, el("b", { textContent: percent(own) }), ` (average ${percent(usual)})`);
  const biggest = Math.max(...model.drivers.map((d) => Math.abs(d.push)));
  box.replaceChildren(
    el("p", { className: "call", textContent: model.verdict }),
    el("p", { textContent: `Ranked ${model.rank} of ${model.companies} companies` }),
    el("div", { className: "scale", ariaHidden: "true" },
      el("i", { textContent: "Sell" }), el("i", { textContent: "Hold" }), el("i", { textContent: "Buy" }),
      el("b", { style: `left:${100 * model.place}%` })),
    el("p", { className: "soft", textContent: "Over the next 12 months, chance to" }),
    el("ul", { className: "chances" },
      chance("Beat its sector by over 10 points", model.buy, model.usual_buy),
      chance("Trail its sector by over 10 points", model.sell, model.usual_sell)),
    el("h3", { textContent: "What sets it apart" }),
    el("ul", { className: "drivers" }, ...model.drivers.map((d) =>
      el("li", {},
        `${d.name}, towards ${d.push > 0 ? "Buy" : "Sell"}`,
        el("small", { textContent: d.detail }),
        el("span", { className: "push", ariaHidden: "true" },
          el("i", { className: d.push > 0 ? "" : "down", style: `width:${(100 * Math.abs(d.push)) / biggest}%` }))))),
    el("p", { className: "soft tested", textContent: `The top 30% of the index are Buys and the bottom 30% are Sells. ${model.tested}` }),
  );
}

const KINDS = [["thesis", "Why"], ["catalyst", "What could move it"], ["risk", "Risks"], ["projection", "Forecasts"]];

function finding(item) {
  const text = item.kind === "projection"
    ? `${item.label}, ${item.period}: ${item.value.toLocaleString("en-US")} ${item.unit}`
    : item.label;
  return el("li", {}, text,
    el("details", {},
      el("summary", { textContent: `Source, page ${item.page}` }),
      el("blockquote", { textContent: item.quote })));
}

const targetText = (r) =>
  r.price_target ? `${r.price_target.toLocaleString("en-US")} ${r.currency || ""}`.trim() : "None";

function reportCard(r) {
  const lists = KINDS.flatMap(([kind, title]) => {
    const items = r.findings.filter((f) => f.kind === kind);
    return items.length ? [el("h4", { textContent: title }), el("ul", {}, ...items.map(finding))] : [];
  });
  return el("article", { className: "report" },
    el("div", {},
      el("h3", { textContent: r.broker }),
      el("p", { className: "soft", textContent: r.published ? day(r.published) : "Date not confirmed" }),
      el("p", { textContent: r.rating ? `Rating: ${r.rating} (${r.rating_as_written})` : "No confirmed rating" }),
      el("p", { textContent: `Target: ${targetText(r)}` }),
      el("p", { className: "verdict", textContent: r.verdict }),
      el("p", { textContent: `${r.why[0].toUpperCase()}${r.why.slice(1)}.` }),
      r.target && el("p", { className: "soft", textContent: `${signed(r.target.move)} from today’s price. ${r.target.explained}.` })),
    el("div", {}, ...(lists.length ? lists : [el("p", { className: "soft", textContent: "No other findings were confirmed." })])));
}

function showReports(reports) {
  $("reports").replaceChildren(...(reports.length
    ? reports.map(reportCard)
    : [el("p", { className: "soft", textContent: "No reports on this company yet. Put a PDF in data/reports and run: python -m marksights.reports.read" })]));
  targets = reports.filter((r) => r.target).map((r) => ({ broker: r.broker, value: r.target.value }));
  drawTargets();
}

function showNews(news) {
  $("news").replaceChildren(...(news.length ? news.map((n) => {
    // Only ever link to web pages.
    const link = /^https?:\/\//.test(n.url || "")
      ? el("a", { href: n.url, target: "_blank", rel: "noopener noreferrer", textContent: n.headline })
      : el("span", { textContent: n.headline });
    return el("li", {}, link, el("small", { textContent: [n.publisher, day(n.at)].filter(Boolean).join(", ") }));
  }) : [el("li", { className: "soft", textContent: "No recent news stored." })]));
}

// --- pages -------------------------------------------------------------------

let visit = 0; // goes up with every page change, so late answers for an old page are dropped
const pause = (ms) => new Promise((done) => setTimeout(done, ms));

function only(id) {
  for (const name of ["library", "company", "message"]) $(name).hidden = name !== id;
}

async function openCompany(ticker, mine) {
  const data = await ask(`company/${encodeURIComponent(ticker)}`);
  if (mine !== visit) return;
  document.title = `${data.ticker} · Marksights`;
  only("company");
  $("name").textContent = `${data.name} (${data.ticker})`;
  $("sector").textContent = data.sector || "Not in the S&P 500";
  const price = data.price;
  $("price").textContent = price ? money(price.close) : "No price";
  $("change").textContent = price?.change != null ? `${price.change >= 0 ? "▲" : "▼"} ${signed(price.change, 2)}` : "";
  $("price-date").textContent = price ? `Close on ${day(price.date)}` : "";
  showFacts(price);
  showNews(data.news);

  if (!chart) makeChart();
  closes = data.closes;
  targets = [];
  drawTargets();
  line.setData([]);
  $("range-change").textContent = "";
  $("chart-note").textContent = closes.length ? "Prices are adjusted for share splits." : "We have no prices for this company.";
  drawRange();
  $("model").replaceChildren();
  $("reports").replaceChildren();

  for (;;) {
    const answer = await ask(`company/${encodeURIComponent(ticker)}/verdict`);
    if (mine !== visit) return;
    showModel(answer);
    showReports(answer.reports);
    showFacts(price, answer.model?.facts);
    if (answer.status !== "thinking") return;
    await pause(3000);
    if (mine !== visit) return;
  }
}

async function openLibrary(mine) {
  document.title = "Marksights";
  for (;;) {
    const { status, problem, reports } = await ask("reports");
    if (mine !== visit) return;
    only("library");
    $("library-table").hidden = !reports.length;
    $("library-note").textContent = !reports.length
      ? "None yet. Search for a company above, or put PDFs in data/reports and run: python -m marksights.reports.read"
      : status === "thinking" ? "The model is working out the whole index. The first time takes a minute or two." : problem;
    $("library-table").tBodies[0].replaceChildren(...reports.map((r) =>
      el("tr", {},
        el("td", {}, el("a", { href: `#${encodeURIComponent(r.ticker)}`, textContent: `${r.company || r.ticker} (${r.ticker})` })),
        ...[r.broker, r.published ? day(r.published) : "Not confirmed", r.rating || "No rating",
          targetText(r), status === "thinking" ? "Working it out" : r.verdict].map((text) => el("td", { textContent: text })))));
    if (status !== "thinking") return;
    await pause(3000);
    if (mine !== visit) return;
  }
}

async function route() {
  const mine = ++visit;
  const ticker = decodeURIComponent(location.hash.slice(1));
  $("ticker").value = ticker;
  try {
    await (ticker ? openCompany(ticker, mine) : openLibrary(mine));
  } catch (error) {
    if (mine !== visit) return;
    $("message").textContent = error instanceof TypeError
      ? "Could not reach the server. Is python -m marksights.web still running?" : error.message;
    only("message");
    console.error(error);
  }
}

$("ranges").append(...RANGES.map((name) =>
  el("button", { type: "button", textContent: name, onclick: () => { range = name; drawRange(); } })));
$("search").addEventListener("submit", (event) => {
  event.preventDefault();
  const ticker = $("ticker").value.trim().toUpperCase();
  if (ticker) location.hash = encodeURIComponent(ticker);
});
addEventListener("hashchange", route);
ask("companies").then((all) =>
  $("companies").append(...all.map((c) => el("option", { value: c.ticker, textContent: c.name }))), () => {});
route();
