const PARTICIPANT_ID_RE = /^[A-Za-z0-9_-]{8,64}$/;
const NO_STORE_HEADERS = {
  "Content-Type": "application/json; charset=utf-8",
  "Cache-Control": "no-store",
};

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: NO_STORE_HEADERS,
  });
}

function isPlainObject(val) {
  return val !== null && typeof val === "object" && !Array.isArray(val);
}

function coerceBoundedMeta(val, fieldName) {
  if (val === undefined || val === null) {
    return { ok: true, value: "" };
  }
  if (typeof val === "object") {
    return { ok: false, error: `${fieldName} must be a scalar value.` };
  }
  return { ok: true, value: String(val).trim().slice(0, 64) };
}

function parseViewportDim(val, fieldName) {
  if (val === undefined || val === null) {
    return { ok: true, value: 0 };
  }
  if (typeof val !== "number" || !Number.isFinite(val) || !Number.isInteger(val) || val < 0) {
    return { ok: false, error: `${fieldName} must be a non-negative finite integer.` };
  }
  return { ok: true, value: val };
}

function fnv1a32(str) {
  let hash = 0x811c9dc5;
  const bytes = new TextEncoder().encode(str);
  for (let i = 0; i < bytes.length; i += 1) {
    hash ^= bytes[i];
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffleForParticipant(quoteIds, participantId) {
  const arr = quoteIds.slice();
  const rand = mulberry32(fnv1a32(participantId));
  for (let i = arr.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rand() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
  return arr;
}

function safeJsonParse(text, fallback) {
  try {
    return JSON.parse(text);
  } catch {
    return fallback;
  }
}

async function resolveAuthoritativeQuotePool(context, fallbackQuoteIds) {
  if (context.env && context.env.ASSETS && typeof context.env.ASSETS.fetch === "function") {
    const manifestUrl = new URL("/public_manifest.json", context.request.url);
    const manifestResp = await context.env.ASSETS.fetch(manifestUrl);
    if (!manifestResp.ok) {
      return { ok: false, status: 500, error: "Failed to load public_manifest.json." };
    }
    let manifest;
    try {
      manifest = await manifestResp.json();
    } catch {
      return { ok: false, status: 500, error: "Invalid public_manifest.json." };
    }
    const quotes = Array.isArray(manifest?.quotes) ? manifest.quotes : [];
    const pool = quotes
      .map((q) => (typeof q?.quote_id === "string" ? q.quote_id.trim() : ""))
      .filter((qid) => qid.length > 0 && qid.length <= 128);
    if (pool.length === 0) {
      return { ok: false, status: 500, error: "public_manifest.json contains no quotes." };
    }
    return { ok: true, pool: Array.from(new Set(pool)) };
  }

  if (!Array.isArray(fallbackQuoteIds) || fallbackQuoteIds.length === 0 || fallbackQuoteIds.length > 200) {
    return { ok: false, status: 400, error: "quote_ids must be a non-empty array (1..200)." };
  }
  const validated = [];
  const seen = new Set();
  for (const item of fallbackQuoteIds) {
    if (typeof item !== "string") {
      return { ok: false, status: 400, error: "quote_ids must contain strings only." };
    }
    const trimmed = item.trim();
    if (!trimmed || trimmed.length > 128) {
      return { ok: false, status: 400, error: "Each quote_id must be 1..128 characters." };
    }
    if (!seen.has(trimmed)) {
      seen.add(trimmed);
      validated.push(trimmed);
    }
  }
  return { ok: true, pool: validated };
}

async function buildRegisteredPayload(db, participantRow) {
  const participantId = participantRow.participant_id;
  const quoteOrder = safeJsonParse(participantRow.quote_order_json, []);
  const orderList = Array.isArray(quoteOrder) ? quoteOrder : [];

  const subRes = await db
    .prepare("SELECT quote_id, telemetry_json FROM submissions WHERE participant_id = ? ORDER BY id ASC")
    .bind(participantId)
    .all();

  const rows = Array.isArray(subRes?.results) ? subRes.results : [];
  const completedQuoteIds = [];
  const submittedTelemetry = [];
  for (const row of rows) {
    completedQuoteIds.push(row.quote_id);
    submittedTelemetry.push({
      quote_id: row.quote_id,
      telemetry: safeJsonParse(row.telemetry_json, {}),
    });
  }

  const completedSet = new Set(completedQuoteIds);
  const completedCount = orderList.filter((qid) => completedSet.has(qid)).length;
  const total = orderList.length;

  return {
    registered: true,
    participant_id: participantId,
    quote_order: orderList,
    completed_quote_ids: completedQuoteIds,
    submitted_telemetry: submittedTelemetry,
    total,
    completed: completedCount,
    done: total > 0 && completedCount >= total,
    cohort_code: participantRow.cohort_code ?? "",
    experience_level: participantRow.experience_level ?? "",
    input_setup: participantRow.input_setup ?? "",
  };
}

export async function onRequestPost(context) {
  const db = context.env?.DB;
  if (!db) {
    return jsonResponse({ error: "Database binding DB is not configured." }, 503);
  }

  let body;
  try {
    body = await context.request.json();
  } catch {
    return jsonResponse({ error: "Invalid JSON body." }, 400);
  }

  if (!isPlainObject(body)) {
    return jsonResponse({ error: "Request body must be a JSON object." }, 400);
  }

  const participantId = typeof body.participant_id === "string" ? body.participant_id.trim() : "";
  if (!PARTICIPANT_ID_RE.test(participantId)) {
    return jsonResponse(
      { error: "participant_id must match ^[A-Za-z0-9_-]{8,64}$." },
      400
    );
  }

  const existing = await db
    .prepare("SELECT * FROM participants WHERE participant_id = ?")
    .bind(participantId)
    .first();

  if (existing) {
    const payload = await buildRegisteredPayload(db, existing);
    return jsonResponse(payload, 200);
  }

  if (body.check_only === true) {
    return jsonResponse(
      {
        registered: false,
        participant_id: participantId,
        quote_order: [],
        completed_quote_ids: [],
        submitted_telemetry: [],
      },
      200
    );
  }

  if (body.consent_given !== true) {
    return jsonResponse({ error: "consent_given must be true to register." }, 400);
  }

  const cohort = coerceBoundedMeta(body.cohort_code, "cohort_code");
  if (!cohort.ok) return jsonResponse({ error: cohort.error }, 400);
  const exp = coerceBoundedMeta(body.experience_level, "experience_level");
  if (!exp.ok) return jsonResponse({ error: exp.error }, 400);
  const inputSetup = coerceBoundedMeta(body.input_setup, "input_setup");
  if (!inputSetup.ok) return jsonResponse({ error: inputSetup.error }, 400);
  const deviceClass = coerceBoundedMeta(body.device_class, "device_class");
  if (!deviceClass.ok) return jsonResponse({ error: deviceClass.error }, 400);

  const vw = parseViewportDim(body.viewport_w, "viewport_w");
  if (!vw.ok) return jsonResponse({ error: vw.error }, 400);
  const vh = parseViewportDim(body.viewport_h, "viewport_h");
  if (!vh.ok) return jsonResponse({ error: vh.error }, 400);

  const poolRes = await resolveAuthoritativeQuotePool(context, body.quote_ids);
  if (!poolRes.ok) {
    return jsonResponse({ error: poolRes.error }, poolRes.status);
  }

  const quoteOrder = shuffleForParticipant(poolRes.pool, participantId);
  const createdAtUtc = new Date().toISOString();

  await db
    .prepare(
      `INSERT OR IGNORE INTO participants (
        participant_id, cohort_code, experience_level, input_setup,
        device_class, viewport_w, viewport_h, consent_given,
        quote_order_json, created_at_utc
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
    )
    .bind(
      participantId,
      cohort.value,
      exp.value,
      inputSetup.value,
      deviceClass.value,
      vw.value,
      vh.value,
      1,
      JSON.stringify(quoteOrder),
      createdAtUtc
    )
    .run();

  const created = await db
    .prepare("SELECT * FROM participants WHERE participant_id = ?")
    .bind(participantId)
    .first();

  if (!created) {
    return jsonResponse({ error: "Failed to persist participant session." }, 500);
  }

  const payload = await buildRegisteredPayload(db, created);
  return jsonResponse(payload, 200);
}
