#!/usr/bin/env node
"use strict";

const fs = require("node:fs");
const path = require("node:path");

const MAX_INPUT_BYTES = 16 * 1024 * 1024; // 16 MiB fail-closed cap
const CLI_VERSION = "0.2.3";
const REPO_ROOT = path.resolve(__dirname, "..");

function loadMoonBitLib() {
  const candidates = [
    path.join(REPO_ROOT, "_build", "js", "release", "build", "js", "js.js"),
    path.join(REPO_ROOT, "_build", "js", "debug", "build", "js", "js.js"),
    path.join(REPO_ROOT, "target", "js", "release", "build", "js", "js.js"),
    path.join(REPO_ROOT, "target", "js", "debug", "build", "js", "js.js"),
  ];
  for (const p of candidates) {
    if (fs.existsSync(p)) {
      return require(p);
    }
  }
  throw new Error(
    "Compiled MoonBit JS library not found. Run `moon build --target js --release` first."
  );
}

function readBytesFailClosed(filePath) {
  let stat;
  try {
    stat = fs.statSync(filePath);
  } catch (err) {
    throw new Error(`Cannot open input file '${filePath}': ${err.message}`);
  }
  if (!stat.isFile()) {
    throw new Error(`Input path is not a regular file: '${filePath}'`);
  }
  if (stat.size > MAX_INPUT_BYTES) {
    throw new Error(
      `Input file '${filePath}' exceeds MAX_INPUT_BYTES (${stat.size} > ${MAX_INPUT_BYTES})`
    );
  }
  const buf = fs.readFileSync(filePath);
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}

function readStdinFailClosed() {
  const chunks = [];
  let total = 0;
  const buf = Buffer.allocUnsafe(65536);
  while (true) {
    let bytesRead = 0;
    try {
      bytesRead = fs.readSync(0, buf, 0, buf.length, null);
    } catch (err) {
      if (err && err.code === "EAGAIN") {
        continue;
      }
      throw new Error(`Failed reading stdin: ${err.message}`);
    }
    if (bytesRead === 0) break;
    total += bytesRead;
    if (total > MAX_INPUT_BYTES) {
      throw new Error(
        `stdin exceeds MAX_INPUT_BYTES (${total} > ${MAX_INPUT_BYTES})`
      );
    }
    chunks.push(Buffer.from(buf.subarray(0, bytesRead)));
  }
  const full = Buffer.concat(chunks, total);
  return new Uint8Array(full.buffer, full.byteOffset, full.byteLength);
}

function writeOutput(outPath, content, exclusive) {
  if (!outPath) {
    process.stdout.write(content.endsWith("\n") ? content : content + "\n");
    return;
  }
  const resolved = path.resolve(outPath);
  const dir = path.dirname(resolved);
  if (!fs.existsSync(dir)) {
    throw new Error(`Output parent directory does not exist: '${dir}'`);
  }
  const payload = content.endsWith("\n") ? content : content + "\n";
  if (exclusive) {
    // Atomic exclusive creation (O_CREAT | O_EXCL via 'wx') — fails closed if target exists
    let fd = null;
    try {
      fd = fs.openSync(resolved, "wx", 0o644);
      fs.writeFileSync(fd, payload, "utf8");
    } catch (err) {
      if (err && err.code === "EEXIST") {
        throw new Error(`Refusing to overwrite existing file (--exclusive): '${outPath}'`);
      }
      throw new Error(`Atomic exclusive write failed for '${outPath}': ${err.message}`);
    } finally {
      if (fd !== null) {
        try {
          fs.closeSync(fd);
        } catch (_) {}
      }
    }
    return;
  }
  // Safe atomic temp-file + rename replacement
  const tmpPath = path.join(
    dir,
    `.gp-tmp-${process.pid}-${Date.now()}-${Math.random().toString(16).slice(2)}`
  );
  try {
    fs.writeFileSync(tmpPath, payload, { encoding: "utf8", flag: "wx" });
    fs.renameSync(tmpPath, resolved);
  } catch (err) {
    try {
      if (fs.existsSync(tmpPath)) fs.unlinkSync(tmpPath);
    } catch (_) {}
    throw new Error(`Failed writing output file '${outPath}': ${err.message}`);
  }
}

function printHelp() {
  const txt = [
    `moonbit-gp CLI v${CLI_VERSION} (pure MoonBit GPR & Bayesian Optimization engine)`,
    "",
    "Usage:",
    "  node tools/gp.cjs <command> [input] [options]",
    "",
    "Commands:",
    "  fit <file|--stdin>         Fit Gaussian Process Regressor (Cholesky + L-BFGS-B)",
    "  predict <file|--stdin>     Fit GP and predict posterior mean/std/95% CI [--cov]",
    "  eval <file|--stdin>        Fit GP and evaluate held-out RMSE/MAE/R2/NLPD/95% coverage",
    "  lml <file|--stdin>         Evaluate exact Log Marginal Likelihood & analytical gradients",
    "  loocv <file|--stdin>       Compute exact closed-form LOOCV (Rasmussen & Williams Eq. 5.12)",
    "  suggest <file|--stdin>     Suggest next query or parallel q-EI batch [--batch N] [--acq SPEC]",
    "  bo-bench                   Run built-in BO benchmark [--benchmark forrester|branin|himmelblau|hartmann3d]",
    "  audit <file|--stdin>       Run fail-closed numerical audit certificate (exit 0 pass / 3 fail)",
    "  diff <fileA> <fileB>       Verify model/prediction parity across unit/encoding twins [--tol 1e-10]",
    "  render-svg <file|--stdin>  Render offline SVG posterior & acquisition diagnostics",
    "  render-html <file|--stdin> Render offline HTML5 diagnostic dashboard",
    "  kernel-eval <file|--stdin> Evaluate exact Gram matrix K and analytical gradients dK",
    "",
    "Options:",
    "  --stdin                    Read raw bytes from stdin (16 MiB cap; UTF-8/UTF-16 LE/BE BOM)",
    "  --out <path>               Write output to file instead of stdout",
    "  --exclusive                Fail closed (exit 2) if --out path already exists (atomic O_EXCL)",
    "  --kernel <expr>            Override kernel expression (e.g. 'Constant(1.0)*Matern52(0.3)+White(1e-4)')",
    "  --alpha <num>              Override diagonal observation noise variance alpha (>= 0)",
    "  --normalize-y              Enable target standardization",
    "  --no-normalize-y           Disable target standardization",
    "  --no-opt                   Skip L-BFGS-B hyperparameter optimization (fixed kernel)",
    "  --cov                      Include full M x M posterior covariance matrix in `predict`",
    "  --restarts <int>           Multi-start L-BFGS-B restarts (default: 3)",
    "  --acq <spec>               Acquisition: ei(0.01), log_ei(0.01), ucb(2.0), pi(0.01), thompson",
    "  --batch <int>              Parallel Kriging Believer q-EI batch size (default: 1)",
    "  --tol <num>                Tolerance for `diff` gate (default: 1e-10)",
    "  --benchmark <name>         Benchmark for `bo-bench` (default: forrester)",
    "  --n-init <int>             Initial Halton design points for `bo-bench` (default: 6)",
    "  --n-iter <int>             Sequential BO iterations for `bo-bench` (default: 10)",
    "  --seed <int>               Deterministic PRNG seed (default: 42)",
    "  --tamper-lml               Inject +1e-3 LML tamper into `audit` (P0-5 negative control)",
    "  --version                  Print version and exit 0",
    "  --help                     Print this help and exit 0",
    "",
    "Exit Codes:",
    "  0  Success / audit certified / diff passed",
    "  2  CLI usage, IO, >16 MiB cap, encoding, parse, or --exclusive collision error",
    "  3  Audit certificate failed (certified=false) or diff exceeded --tol",
  ].join("\n");
  process.stdout.write(txt + "\n");
}

function parseStrictNumber(flag, val) {
  if (val === undefined || val === null || val === "") {
    throw new Error(`Missing value for ${flag}`);
  }
  const n = Number(val);
  if (!Number.isFinite(n)) {
    throw new Error(`Invalid numeric value for ${flag}: '${val}'`);
  }
  return n;
}

function parseStrictInt(flag, val) {
  const n = parseStrictNumber(flag, val);
  if (!Number.isInteger(n)) {
    throw new Error(`Expected integer value for ${flag}: '${val}'`);
  }
  return n;
}

function parseArgs(argv) {
  const opts = {
    command: "",
    positionals: [],
    stdin: false,
    out: "",
    exclusive: false,
    kernel: "",
    alpha: -1.0,
    normalizeY: -1,
    optimize: true,
    cov: false,
    restarts: 3,
    acq: "",
    batch: 1,
    tol: 1.0e-10,
    benchmark: "forrester",
    nInit: 6,
    nIter: 10,
    seed: 42,
    tamperLml: false,
    help: false,
    version: false,
  };
  let i = 0;
  while (i < argv.length) {
    const a = argv[i];
    if (a === "--help" || a === "-h") {
      opts.help = true;
      i += 1;
    } else if (a === "--version" || a === "-V") {
      opts.version = true;
      i += 1;
    } else if (a === "--stdin") {
      opts.stdin = true;
      i += 1;
    } else if (a === "--exclusive") {
      opts.exclusive = true;
      i += 1;
    } else if (a === "--normalize-y") {
      opts.normalizeY = 1;
      i += 1;
    } else if (a === "--no-normalize-y") {
      opts.normalizeY = 0;
      i += 1;
    } else if (a === "--no-opt") {
      opts.optimize = false;
      i += 1;
    } else if (a === "--cov") {
      opts.cov = true;
      i += 1;
    } else if (a === "--tamper-lml") {
      opts.tamperLml = true;
      i += 1;
    } else if (a === "--out") {
      if (i + 1 >= argv.length) throw new Error("Missing path after --out");
      opts.out = argv[i + 1];
      i += 2;
    } else if (a === "--kernel") {
      if (i + 1 >= argv.length) throw new Error("Missing expression after --kernel");
      opts.kernel = argv[i + 1];
      i += 2;
    } else if (a === "--alpha") {
      opts.alpha = parseStrictNumber("--alpha", argv[i + 1]);
      if (opts.alpha < 0) throw new Error("--alpha must be >= 0");
      i += 2;
    } else if (a === "--restarts") {
      opts.restarts = parseStrictInt("--restarts", argv[i + 1]);
      if (opts.restarts < 0) throw new Error("--restarts must be >= 0");
      i += 2;
    } else if (a === "--acq") {
      if (i + 1 >= argv.length) throw new Error("Missing value after --acq");
      opts.acq = argv[i + 1];
      i += 2;
    } else if (a === "--batch") {
      opts.batch = parseStrictInt("--batch", argv[i + 1]);
      if (opts.batch <= 0) throw new Error("--batch must be > 0");
      i += 2;
    } else if (a === "--tol") {
      opts.tol = parseStrictNumber("--tol", argv[i + 1]);
      if (opts.tol < 0) throw new Error("--tol must be >= 0");
      i += 2;
    } else if (a === "--benchmark") {
      if (i + 1 >= argv.length) throw new Error("Missing name after --benchmark");
      opts.benchmark = argv[i + 1];
      i += 2;
    } else if (a === "--n-init") {
      opts.nInit = parseStrictInt("--n-init", argv[i + 1]);
      i += 2;
    } else if (a === "--n-iter") {
      opts.nIter = parseStrictInt("--n-iter", argv[i + 1]);
      i += 2;
    } else if (a === "--seed") {
      opts.seed = parseStrictInt("--seed", argv[i + 1]);
      i += 2;
    } else if (a.startsWith("-")) {
      throw new Error(`Unknown option: '${a}'`);
    } else if (!opts.command) {
      opts.command = a;
      i += 1;
    } else {
      opts.positionals.push(a);
      i += 1;
    }
  }
  return opts;
}

function getSingleInputBytes(opts) {
  if (opts.stdin && opts.positionals.length > 0) {
    throw new Error("Specify either --stdin or an input file path, not both.");
  }
  if (opts.stdin) {
    return readStdinFailClosed();
  }
  if (opts.positionals.length !== 1) {
    throw new Error(
      `Command '${opts.command}' requires exactly one input file path or --stdin.`
    );
  }
  return readBytesFailClosed(opts.positionals[0]);
}

function dispatch(opts, lib) {
  switch (opts.command) {
    case "fit": {
      const raw = getSingleInputBytes(opts);
      return JSON.parse(
        lib.gp_fit_bytes(
          raw,
          opts.kernel,
          opts.alpha,
          opts.normalizeY,
          opts.optimize,
          opts.restarts,
          opts.seed
        )
      );
    }
    case "predict": {
      const raw = getSingleInputBytes(opts);
      return JSON.parse(
        lib.gp_predict_bytes(
          raw,
          opts.kernel,
          opts.alpha,
          opts.normalizeY,
          opts.optimize,
          opts.cov,
          opts.restarts,
          opts.seed
        )
      );
    }
    case "eval": {
      const raw = getSingleInputBytes(opts);
      return JSON.parse(
        lib.gp_eval_bytes(
          raw,
          opts.kernel,
          opts.alpha,
          opts.normalizeY,
          opts.optimize,
          opts.restarts,
          opts.seed
        )
      );
    }
    case "lml": {
      const raw = getSingleInputBytes(opts);
      return JSON.parse(
        lib.gp_lml_bytes(raw, opts.kernel, opts.alpha, opts.normalizeY)
      );
    }
    case "loocv": {
      const raw = getSingleInputBytes(opts);
      return JSON.parse(
        lib.gp_loocv_bytes(
          raw,
          opts.kernel,
          opts.alpha,
          opts.normalizeY,
          opts.optimize,
          opts.restarts,
          opts.seed
        )
      );
    }
    case "suggest": {
      const raw = getSingleInputBytes(opts);
      return JSON.parse(
        lib.gp_suggest_bytes(
          raw,
          opts.acq,
          opts.batch,
          opts.optimize,
          opts.seed
        )
      );
    }
    case "bo-bench": {
      if (opts.positionals.length > 0) {
        throw new Error("Command 'bo-bench' does not accept positional file arguments.");
      }
      return JSON.parse(
        lib.gp_bo_bench(
          opts.benchmark,
          opts.acq,
          opts.nInit,
          opts.nIter,
          opts.seed
        )
      );
    }
    case "audit": {
      const raw = getSingleInputBytes(opts);
      return JSON.parse(
        lib.gp_audit_bytes(
          raw,
          opts.kernel,
          opts.alpha,
          opts.normalizeY,
          opts.optimize,
          opts.tamperLml,
          opts.seed
        )
      );
    }
    case "diff": {
      if (opts.stdin || opts.positionals.length !== 2) {
        throw new Error("Command 'diff' requires exactly two input file paths: diff <fileA> <fileB>.");
      }
      const rawA = readBytesFailClosed(opts.positionals[0]);
      const rawB = readBytesFailClosed(opts.positionals[1]);
      return JSON.parse(
        lib.gp_diff_bytes(rawA, rawB, opts.optimize, opts.tol, opts.seed)
      );
    }
    case "render-svg": {
      const raw = getSingleInputBytes(opts);
      return JSON.parse(
        lib.gp_render_svg_bytes(raw, opts.optimize, opts.seed)
      );
    }
    case "render-html": {
      const raw = getSingleInputBytes(opts);
      return JSON.parse(
        lib.gp_render_html_bytes(raw, opts.optimize, opts.seed)
      );
    }
    case "kernel-eval": {
      const raw = getSingleInputBytes(opts);
      return JSON.parse(lib.gp_kernel_eval_json(raw));
    }
    default:
      throw new Error(`Unknown command '${opts.command}'. Run with --help for usage.`);
  }
}

function main() {
  try {
    const opts = parseArgs(process.argv.slice(2));
    if (opts.version) {
      process.stdout.write(`moonbit-gp ${CLI_VERSION}\n`);
      process.exit(0);
    }
    if (opts.help || !opts.command) {
      printHelp();
      process.exit(opts.help ? 0 : 2);
    }
    if (opts.exclusive && !opts.out) {
      throw new Error("--exclusive requires --out <path>.");
    }
    const lib = loadMoonBitLib();
    const res = dispatch(opts, lib);
    if (res.error) {
      process.stderr.write(`ERROR: ${res.error}\n`);
      process.exit(res.exit_code || 2);
    }
    writeOutput(opts.out, res.output, opts.exclusive);
    process.exit(typeof res.exit_code === "number" ? res.exit_code : 0);
  } catch (err) {
    process.stderr.write(`ERROR: ${err.message}\n`);
    process.exit(2);
  }
}

main();
