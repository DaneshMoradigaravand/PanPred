/* PanPred graphical interface.
 *
 * Everything the user sees comes from text the server returns, which in turn
 * can contain file names the user chose and gene names from their own files, so
 * every value reaches the DOM through textContent rather than innerHTML.
 */
(function () {
  "use strict";

  var state = {
    source: "upload",
    files: [],
    features: null,
    panel: null,
    models: [],
    selected: [],
    last: null
  };

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function byId(id) {
    return document.getElementById(id);
  }

  function setStatus(message, kind) {
    var node = byId("status");
    node.textContent = message || "";
    node.className = "status" + (kind ? " " + kind : "");
  }

  function humanBytes(n) {
    if (n < 1024) return n + " B";
    if (n < 1024 * 1024) return (n / 1024).toFixed(1) + " KB";
    return (n / (1024 * 1024)).toFixed(1) + " MB";
  }

  /* ------------------------------------------------------------- startup */
  function loadStatus() {
    fetch("/api/status")
      .then(function (r) { return r.json(); })
      .then(function (data) {
        byId("version").textContent = "version " + data.version;
        if (!data.example_available) {
          var exampleRadio = document.querySelector('input[name=source][value=example]');
          if (exampleRadio) {
            exampleRadio.disabled = true;
            exampleRadio.parentNode.classList.add("disabled");
          }
          byId("example-hint").textContent =
            "The bundled example is not present in this installation.";
        }
        state.models = data.models || [];
        renderModels();
        var panelNode = byId("panel-state");
        if (data.panel_present) {
          panelNode.textContent = "Using " + data.panel;
          panelNode.className = "panel-state ok";
        } else {
          panelNode.textContent =
            "None configured. Needed only to predict from an assembly.";
          panelNode.className = "panel-state warn";
        }
      })
      .catch(function () {
        setStatus("Could not reach the PanPred service.", "error");
      });
  }

  function renderModels() {
    var container = byId("models");
    container.textContent = "";
    var help = byId("model-help");
    if (!state.models.length) {
      help.textContent =
        "No trained models found. Train one with: panpred train --metadata ... --genes ... --drug CIP --output models/";
      help.className = "hint warn";
      byId("toggle-models").hidden = true;
      return;
    }
    help.textContent = "Held-out accuracy is shown beside each model.";
    help.className = "hint";
    // Each group header carries its own select all / select none, so the single
    // toggle that used to sit above one flat list has nothing left to do.
    byId("toggle-models").hidden = true;

    var resistance = state.models.filter(function (m) { return m.task !== "regression"; });
    var growth = state.models.filter(function (m) { return m.task === "regression"; });

    // Resistance models are ticked by default and growth models are not: a
    // genome dropped in without a second thought should answer the question
    // PanPred has always answered, and 33 growth conditions at once is a lot to
    // read. Ticking the group header turns them on.
    if (resistance.length) {
      appendModelGroup(container, "Resistance \u2014 susceptible or resistant", resistance, true);
    }
    if (growth.length) {
      appendModelGroup(
        container,
        "Growth under sub-inhibitory concentrations",
        growth,
        false
      );
      help.textContent =
        "Held-out accuracy for resistance models, Spearman's rho for growth models.";
    }
    readSelection();
  }

  function appendModelGroup(container, title, models, checked) {
    var group = el("div", "modelgroup");
    var header = el("div", "modelgroup-header");
    header.appendChild(el("span", "modelgroup-title", title));
    var all = el("button", "link");
    all.type = "button";
    all.textContent = checked ? "select none" : "select all";
    all.addEventListener("click", function () {
      var boxes = group.querySelectorAll("input[type=checkbox]");
      var anyChecked = Array.prototype.some.call(boxes, function (b) { return b.checked; });
      Array.prototype.forEach.call(boxes, function (b) { b.checked = !anyChecked; });
      all.textContent = anyChecked ? "select all" : "select none";
      readSelection();
    });
    header.appendChild(all);
    group.appendChild(header);

    models.forEach(function (model) {
      var card = el("label", "modelcard");
      var box = el("input");
      box.type = "checkbox";
      box.value = model.file;
      box.checked = checked;
      box.addEventListener("change", readSelection);
      card.appendChild(box);
      var body = el("div", "modelcard-body");
      var bits = [model.model, model.input_model];
      if (model.task === "regression") {
        body.appendChild(el("strong", null, model.describes || model.condition));
        if (model.spearman) bits.push("rho " + Number(model.spearman).toFixed(2));
      } else {
        body.appendChild(el("strong", null, model.drug + " \u2014 " + model.drug_name));
        if (model.accuracy) bits.push(Number(model.accuracy).toFixed(2));
      }
      var meta = el("span", "modelcard-meta");
      meta.textContent = bits.join(" \u00b7 ");
      body.appendChild(meta);
      card.appendChild(body);
      group.appendChild(card);
    });
    container.appendChild(group);
  }

  function updatePredictLabel() {
    var button = byId("btn-predict");
    if (!button) return;
    var growth = state.selected.filter(function (f) { return f.indexOf("growth_") === 0; }).length;
    var other = state.selected.length - growth;
    if (growth && other) button.textContent = "Predict resistance and growth";
    else if (growth) button.textContent = "Predict growth";
    else button.textContent = "Predict resistance";
  }

  function readSelection() {
    state.selected = Array.prototype.slice
      .call(document.querySelectorAll("#models input[type=checkbox]"))
      .filter(function (b) { return b.checked; })
      .map(function (b) { return b.value; });
    updatePredictLabel();
  }

  /* ---------------------------------------------------------- file input */
  function renderFiles() {
    var list = byId("filelist");
    list.textContent = "";
    state.files.forEach(function (file, index) {
      var item = el("li");
      item.appendChild(el("span", "filename", file.name));
      item.appendChild(el("span", "filesize", humanBytes(file.size)));
      var remove = el("button", "link", "remove");
      remove.addEventListener("click", function () {
        state.files.splice(index, 1);
        renderFiles();
      });
      item.appendChild(remove);
      list.appendChild(item);
    });
  }

  function addFiles(fileList) {
    Array.prototype.slice.call(fileList).forEach(function (file) {
      state.files.push(file);
    });
    renderFiles();
    setStatus("");
  }

  function wireSources() {
    var radios = document.querySelectorAll('input[name=source]');
    Array.prototype.forEach.call(radios, function (radio) {
      radio.addEventListener("change", function () {
        state.source = radio.value;
        Array.prototype.forEach.call(
          document.querySelectorAll(".source-panel"),
          function (node) { node.hidden = node.getAttribute("data-source") !== radio.value; }
        );
        setStatus("");
      });
    });

    byId("kmer").addEventListener("input", function (e) {
      byId("kmer-value").textContent = e.target.value;
    });
    byId("threshold").addEventListener("input", function (e) {
      byId("threshold-value").textContent = Number(e.target.value).toFixed(2);
    });

    byId("toggle-models").addEventListener("click", function () {
      var boxes = document.querySelectorAll("#models input[type=checkbox]");
      var anyChecked = Array.prototype.some.call(boxes, function (b) { return b.checked; });
      Array.prototype.forEach.call(boxes, function (b) { b.checked = !anyChecked; });
      byId("toggle-models").textContent = anyChecked ? "select all" : "select none";
      readSelection();
    });
  }

  function wireDropzone() {
    var zone = byId("dropzone");
    var input = byId("fasta");
    // No synthetic input.click() here. The native window (WKWebView) opens a
    // file dialog only for a click that really landed on the input, so the
    // input covers the whole dropzone and the label points at it; calling
    // click() from script did nothing there, which left drag and drop as the
    // only way in.
    input.addEventListener("change", function () { addFiles(input.files); input.value = ""; });
    ["dragenter", "dragover"].forEach(function (name) {
      zone.addEventListener(name, function (event) {
        event.preventDefault();
        zone.classList.add("dragging");
      });
    });
    ["dragleave", "drop"].forEach(function (name) {
      zone.addEventListener(name, function (event) {
        event.preventDefault();
        zone.classList.remove("dragging");
      });
    });
    // preventDefault above keeps the input from taking the drop itself, so the
    // files arrive once, here, rather than twice.
    zone.addEventListener("drop", function (event) {
      if (event.dataTransfer && event.dataTransfer.files) addFiles(event.dataTransfer.files);
    });
    byId("features").addEventListener("change", function (e) {
      state.features = e.target.files[0] || null;
    });
    byId("panel").addEventListener("change", function (e) {
      state.panel = e.target.files[0] || null;
    });
  }

  /* ------------------------------------------------------------- requests */
  function qcMode() {
    if (!byId("qc-on").checked) return "off";
    return byId("qc-strict").checked ? "strict" : "normal";
  }

  function buildForm() {
    var form = new FormData();
    if (state.source === "upload") {
      state.files.forEach(function (file) { form.append("files", file, file.name); });
    } else if (state.source === "paste") {
      form.append("pasted", byId("pasted").value);
    } else if (state.source === "features" && state.features) {
      form.append("features", state.features, state.features.name);
    } else if (state.source === "example") {
      form.append("use_example", "true");
    }
    if (state.panel) form.append("panel", state.panel, state.panel.name);
    form.append("models", state.selected.join(","));
    form.append("kmer", byId("kmer").value || "31");
    form.append("threshold", byId("threshold").value || "0.8");
    form.append("year", byId("year").value || "");
    form.append("qc_mode", qcMode());
    form.append("force", byId("force").checked ? "true" : "false");
    form.append("explain", byId("explain").checked ? "true" : "false");
    return form;
  }

  function describeInput() {
    if (state.source === "upload") {
      return state.files.length ? null : "Add at least one assembly file.";
    }
    if (state.source === "paste") {
      var text = byId("pasted").value.trim();
      if (!text) return "Paste at least one FASTA record.";
      if (text.charAt(0) !== ">") return "Pasted text must start with a '>' header line.";
      return null;
    }
    if (state.source === "features") {
      return state.features ? null : "Choose a gene presence/absence table.";
    }
    return null;
  }

  function busy(isBusy) {
    byId("btn-predict").disabled = isBusy;
    byId("btn-qc").disabled = isBusy;
    document.body.classList.toggle("busy", isBusy);
  }

  function post(url, form, onOk) {
    busy(true);
    fetch(url, { method: "POST", body: form })
      .then(function (response) {
        return response.json().then(function (data) {
          if (!response.ok) throw new Error(data.detail || "Request failed");
          return data;
        });
      })
      .then(function (data) { busy(false); onOk(data); })
      .catch(function (error) {
        busy(false);
        setStatus(error.message || String(error), "error");
      });
  }

  function onPredict() {
    var problem = describeInput();
    if (problem) {
      setStatus(problem, "error");
      return;
    }
    if (!state.selected.length) {
      setStatus("Select at least one model.", "error");
      return;
    }
    setStatus("Calling genes and predicting\u2026 this can take a minute per genome.", "working");
    post("/api/predict", buildForm(), function (data) {
      state.last = data;
      setStatus("Done.", "ok");
      renderResults(data);
    });
  }

  function onQc() {
    if (state.source !== "upload" || !state.files.length) {
      setStatus("The input check applies to uploaded assemblies.", "error");
      return;
    }
    var form = new FormData();
    state.files.forEach(function (file) { form.append("files", file, file.name); });
    setStatus("Checking assemblies\u2026", "working");
    post("/api/qc", form, function (data) {
      setStatus("Input check finished: " + data.status + ".", data.status === "fail" ? "error" : "ok");
      byId("empty").hidden = true;
      byId("results").hidden = true;
      byId("qc-section").hidden = false;
      renderTiles(data.summary);
      renderQc(data.reports);
      byId("qc-section").scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }

  function renderTiles(summary) {
    var container = byId("qc-tiles");
    container.textContent = "";
    if (!summary) return;
    [
      ["Samples", summary.samples, ""],
      ["Usable", summary.usable, "ok"],
      ["With warnings", summary.with_warnings, "warn"],
      ["Unusable", summary.unusable, "fail"]
    ].forEach(function (entry) {
      var tile = el("div", "tile " + entry[2]);
      tile.appendChild(el("div", "tile-label", entry[0]));
      tile.appendChild(el("div", "tile-value", entry[1]));
      container.appendChild(tile);
    });
  }

  /* -------------------------------------------------------------- results */
  function renderResults(data) {
    byId("empty").hidden = true;
    byId("results").hidden = false;
    byId("qc-section").hidden = !(data.qc && data.qc.length);
    renderTiles(data.qc_summary);

    var notes = byId("result-notes");
    notes.textContent = "";
    (data.notes || []).forEach(function (note) {
      notes.appendChild(el("p", "note", note));
    });
    Object.keys(data.skipped || {}).forEach(function (name) {
      notes.appendChild(el("p", "note error", "Skipped " + name + ": " + data.skipped[name]));
    });

    renderTyping(data.typing || {});
    renderCards(data.predictions || []);
    renderTable(data.predictions || []);
    renderExplanations(data.explanations || {});
    renderQc(data.qc || []);
    byId("results").scrollIntoView({ behavior: "smooth", block: "start" });
  }


  function geneList(title, hits, limit) {
    var wrap = el("div", "genelist");
    wrap.appendChild(el("div", "genelist-title", title + " \u00b7 " + hits.length));
    if (!hits.length) {
      wrap.appendChild(el("div", "genelist-empty", "none found"));
      return wrap;
    }
    var row = el("div", "genechips");
    hits.slice(0, limit).forEach(function (hit) {
      var chip = el("span", "chip", hit.gene);
      chip.title = (hit.description || hit.gene) + " \u2014 " + (hit.identity * 100).toFixed(1) + "% identity";
      row.appendChild(chip);
    });
    wrap.appendChild(row);
    if (hits.length > limit) {
      wrap.appendChild(el("div", "genelist-more", "and " + (hits.length - limit) + " more"));
    }
    return wrap;
  }

  function typingCard(sample, typed) {
    var card = el("article", "card typing-card");
    card.appendChild(el("div", "card-drug", sample));

    var species = typed.species || {};
    var verdict = el("div", "typing-verdict" + (species.is_ecoli ? " ok" : " bad"));
    verdict.appendChild(el("span", "typing-species", species.species || "unknown"));
    verdict.appendChild(el("span", "typing-note", species.is_ecoli
      ? "PanPred's models apply"
      : "PanPred's models are E. coli models and do not apply"));
    card.appendChild(verdict);

    var facts = el("div", "typing-facts");
    var mlst = typed.mlst || {};
    var st = mlst.label || "untypable";
    if (mlst.clonal_complex) st += " \u00b7 " + mlst.clonal_complex;
    [["Sequence type", st, mlst.profile || ""],
     ["Phylo-group", (typed.phylogroup || {}).phylogroup || "", typed.phylogroup_means || ""]
    ].forEach(function (entry) {
      var item = el("div", "typing-fact");
      item.appendChild(el("div", "typing-label", entry[0]));
      item.appendChild(el("div", "typing-value", entry[1]));
      if (entry[2]) item.appendChild(el("div", "typing-sub", entry[2]));
      facts.appendChild(item);
    });
    card.appendChild(facts);

    card.appendChild(geneList("Resistance genes (CARD)", typed.resistance_genes || [], 18));
    card.appendChild(geneList("Virulence genes (VFDB)", typed.virulence_genes || [], 18));
    return card;
  }

  function renderTyping(typing) {
    var container = byId("typing-cards");
    var names = Object.keys(typing || {});
    container.textContent = "";
    byId("typing-section").hidden = !names.length;
    names.forEach(function (sample) {
      container.appendChild(typingCard(sample, typing[sample]));
    });
  }

  function renderCards(rows) {
    var container = byId("result-cards");
    container.textContent = "";
    rows.forEach(function (row) {
      if (row.task === "growth") {
        container.appendChild(growthCard(row));
        return;
      }
      var resistant = row.prediction === "R";
      var inconclusive = row.confidence && row.confidence.indexOf("inconclusive") === 0;
      var unreliable = row.confidence && row.confidence.indexOf("unreliable") === 0;
      var card = el("div", "card " + (unreliable || inconclusive ? "card-unknown" : resistant ? "card-r" : "card-s"));
      card.appendChild(el("div", "card-drug", row.antibiotic + " \u00b7 " + (row.antibiotic_name || "")));
      card.appendChild(el("div", "card-call", inconclusive || unreliable ? "?" : row.prediction));
      card.appendChild(el("div", "card-sample", row.sample));
      if (row.probability_resistant !== undefined && row.probability_resistant !== null) {
        var pct = Math.round(row.probability_resistant * 100);
        var bar = el("div", "bar");
        var fill = el("div", "bar-fill");
        fill.style.width = pct + "%";
        bar.appendChild(fill);
        if (row.probability_low !== undefined && row.probability_high !== undefined) {
          var band = el("div", "bar-band");
          band.style.left = Math.round(row.probability_low * 100) + "%";
          band.style.width = Math.max(1, Math.round((row.probability_high - row.probability_low) * 100)) + "%";
          bar.appendChild(band);
        }
        card.appendChild(bar);
        var text = pct + "% probability resistant";
        if (row.probability_low !== undefined && row.probability_high !== undefined) {
          text += " (" + Math.round(row.probability_low * 100) + "\u2013" +
            Math.round(row.probability_high * 100) + "%)";
        }
        card.appendChild(el("div", "card-prob", text));
      }
      if (row.confidence) card.appendChild(el("div", "card-conf", "confidence: " + row.confidence));
      if (row.feature_coverage !== undefined) {
        card.appendChild(el("div", "card-cov",
          "feature coverage: " + Math.round(row.feature_coverage * 100) + "%"));
      }
      container.appendChild(card);
    });
  }

  function growthCard(row) {
    // A growth prediction is a number on a scale nobody reads off by eye, so
    // the percentile is what the card leads with and the number sits under it.
    var low = row.confidence === "low" || (row.confidence || "").indexOf("unreliable") === 0;
    var card = el("div", "card card-growth" + (low ? " card-unknown" : ""));
    var heading = el("div", "card-drug", row.antibiotic_name || row.antibiotic);
    if (row.concentration) {
      heading.appendChild(document.createTextNode(" \u00b7 "));
      heading.appendChild(el("span", "unit", row.concentration + " \u00b5g/ml"));
    }
    card.appendChild(heading);
    var percentile = row.percentile === undefined || row.percentile === null
      ? "\u2013"
      : Math.round(row.percentile) + ordinal(Math.round(row.percentile));
    card.appendChild(el("div", "card-call", percentile));
    card.appendChild(el("div", "card-sample", row.sample));
    card.appendChild(el("div", "card-prob",
      (row.assay_label || "growth") + ": " + Number(row.prediction).toFixed(2) +
      (row.prediction_low !== undefined && row.prediction_low !== null
        ? " (" + Number(row.prediction_low).toFixed(2) + " to " +
          Number(row.prediction_high).toFixed(2) + ")"
        : "")));
    if (row.direction) card.appendChild(el("div", "card-conf", row.direction));
    if (row.confidence) card.appendChild(el("div", "card-conf", "confidence: " + row.confidence));
    if (row.feature_coverage !== undefined) {
      card.appendChild(el("div", "card-cov",
        "feature coverage: " + Math.round(row.feature_coverage * 100) + "%"));
    }
    return card;
  }

  function ordinal(n) {
    if (n % 100 >= 11 && n % 100 <= 13) return "th";
    if (n % 10 === 1) return "st";
    if (n % 10 === 2) return "nd";
    if (n % 10 === 3) return "rd";
    return "th";
  }

  function renderTable(rows) {
    var table = byId("result-table");
    var growthTable = byId("growth-table");
    table.textContent = "";
    if (growthTable) growthTable.textContent = "";
    if (!rows.length) return;
    var growthRows = rows.filter(function (r) { return r.task === "growth"; });
    rows = rows.filter(function (r) { return r.task !== "growth"; });
    if (growthTable) {
      byId("growth-table-section").hidden = !growthRows.length;
      if (growthRows.length) {
        fillTable(growthTable, growthRows, ["sample", "antibiotic", "concentration",
          "assay_label", "prediction", "prediction_low", "prediction_high", "percentile",
          "confidence", "feature_coverage", "model"]);
      }
    }
    byId("result-table-section").hidden = !rows.length;
    if (!rows.length) return;
    var columns = ["sample", "antibiotic", "prediction", "probability_resistant",
      "probability_low", "probability_high", "confidence", "ensemble_spread",
      "feature_coverage", "model", "calibration"];
    fillTable(table, rows, columns);
  }

  function fillTable(table, rows, columns) {
    table.textContent = "";
    columns = columns.filter(function (c) {
      return rows.some(function (r) { return r[c] !== undefined && r[c] !== null; });
    });
    var thead = el("thead");
    var hrow = el("tr");
    columns.forEach(function (c) { hrow.appendChild(el("th", null, c.replace(/_/g, " "))); });
    thead.appendChild(hrow);
    table.appendChild(thead);
    var body = el("tbody");
    rows.forEach(function (row) {
      var tr = el("tr");
      columns.forEach(function (c) {
        tr.appendChild(el("td", null, row[c] === undefined || row[c] === null ? "" : row[c]));
      });
      body.appendChild(tr);
    });
    table.appendChild(body);
  }

  function renderExplanations(explanations) {
    var container = byId("result-explain");
    container.textContent = "";
    var names = Object.keys(explanations);
    if (!names.length) return;
    container.appendChild(el("h3", null, "Influential genes present in each genome"));
    container.appendChild(el("p", "help",
      "Ranked by how much the model relies on them overall, filtered to those this genome carries. " +
      "Genes marked AMR match PanPred's catalogue of canonical resistance determinants."));
    names.forEach(function (name) {
      var block = el("div", "explain-block");
      block.appendChild(el("h4", null, name));
      var list = el("ul", "genelist");
      explanations[name].forEach(function (gene) {
        var item = el("li");
        item.appendChild(el("code", null, gene.gene));
        if (gene.canonical_resistance_gene) item.appendChild(el("span", "tag tag-amr", "AMR"));
        if (gene.family) item.appendChild(el("span", "tag", gene.family));
        if (gene.confers_resistance_to) {
          item.appendChild(el("span", "genenote", "\u2192 " + gene.confers_resistance_to));
        }
        if (gene.product) item.appendChild(el("span", "genenote", gene.product));
        list.appendChild(item);
      });
      block.appendChild(list);
      container.appendChild(block);
    });
  }

  function renderQc(reports) {
    var container = byId("result-qc");
    container.textContent = "";
    if (!reports || !reports.length) return;
    container.appendChild(el("h3", null, "Quality control"));
    reports.forEach(function (report) {
      var block = el("details", "qc-block " + report.status);
      var summary = el("summary");
      summary.appendChild(el("span", "qc-status " + report.status, report.status.toUpperCase()));
      summary.appendChild(el("span", "qc-sample", report.sample));
      block.appendChild(summary);
      if (report.statistics) {
        var stats = el("dl", "qc-stats");
        Object.keys(report.statistics).forEach(function (key) {
          stats.appendChild(el("dt", null, key.replace(/_/g, " ")));
          stats.appendChild(el("dd", null, report.statistics[key]));
        });
        block.appendChild(stats);
      }
      var list = el("ul", "qc-checks");
      (report.checks || []).forEach(function (check) {
        var item = el("li", check.status);
        item.appendChild(el("span", "qc-status " + check.status, check.status));
        item.appendChild(el("span", "qc-name", check.check));
        item.appendChild(el("span", "qc-message", check.message));
        if (check.expected) item.appendChild(el("span", "qc-expected", "expected " + check.expected));
        list.appendChild(item);
      });
      block.appendChild(list);
      container.appendChild(block);
    });
  }

  function download(name, text, type) {
    var blob = new Blob([text], { type: type });
    var url = URL.createObjectURL(blob);
    var link = el("a");
    link.href = url;
    link.download = name;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
  }

  function wireButtons() {
    byId("btn-predict").addEventListener("click", onPredict);
    byId("btn-qc").addEventListener("click", onQc);
    byId("btn-csv").addEventListener("click", function () {
      if (!state.last) return;
      download("panpred_predictions.csv", state.last.csv || "", "text/csv");
    });
    byId("btn-json").addEventListener("click", function () {
      if (!state.last) return;
      download("panpred_report.json", JSON.stringify(state.last, null, 2), "application/json");
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    wireSources();
    wireDropzone();
    wireButtons();
    loadStatus();
  });
})();
