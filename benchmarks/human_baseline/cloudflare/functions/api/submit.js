const PARTICIPANT_ID_RE = /^[A-Za-z0-9_-]{8,64}$/;
const MAX_BODY_BYTES = 262144;
const MAX_TIME_S = 86400;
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

function validateShippingCost(val) {
  if (val === undefined || val === null) {
    return { ok: true, value: null };
  }
  if (typeof val === "string") {
    if (val.length > 64) {
      return { ok: false, error: "shipping_cost exceeds 64 characters." };
    }
    return { ok: true, value: val };
  }
  if (typeof val === "number" && Number.isFinite(val)) {
    const str = String(val);
    if (str.length > 64) {
      return { ok: false, error: "shipping_cost exceeds 64 characters." };
    }
    return { ok: true, value: str };
  }
  return { ok: false, error: "shipping_cost must be null, a string, or a finite number (<= 64 chars)." };
}

function validateItems(items) {
  if (!Array.isArray(items) || items.length < 1 || items.length > 200) {
    return { ok: false, error: "items must be an array of 1..200 objects." };
  }
  for (let i = 0; i < items.length; i += 1) {
    const row = items[i];
    if (!isPlainObject(row)) {
      return { ok: false, error: `items[${i}] must be a plain object.` };
    }
    const keys = Object.keys(row);
    if (keys.length > 32) {
      return { ok: false, error: `items[${i}] has too many keys.` };
    }
    for (const key of keys) {
      if (key.length > 64) {
        return { ok: false, error: `items[${i}] contains a key exceeding 64 characters.` };
      }
      const cell = row[key];
      const isScalar =
        cell === null ||
        typeof cell === "string" ||
        typeof cell === "boolean" ||
        (typeof cell === "number" && Number.isFinite(cell));
      if (!isScalar) {
        return { ok: false, error: `items[${i}].${key} must be a scalar value.` };
      }
      if (cell !== null && String(cell).length > 2000) {
        return { ok: false, error: `items[${i}].${key} exceeds 2000 characters.` };
      }
    }
  }
  return { ok: true };
}

function validateFiniteTime(val, fieldName, required) {
  if (val === undefined || val === null) {
    if (required) {
      return { ok: false, error: `telemetry.${fieldName} is required.` };
    }
    return { ok: true };
  }
  if (typeof val !== "number" || !Number.isFinite(val) || val < 0 || val > MAX_TIME_S) {
    return {
      ok: false,
      error: `telemetry.${fieldName} must be a finite number between 0 and ${MAX_TIME_S}.`,
    };
  }
  return { ok: true };
}

function validateTelemetry(telemetry) {
  if (!isPlainObject(telemetry)) {
    return { ok: false, error: "telemetry must be a plain object." };
  }
  const activeCheck = validateFiniteTime(telemetry.active_time_s, "active_time_s", true);
  if (!activeCheck.ok) return activeCheck;

  const wallCheck = validateFiniteTime(telemetry.wall_time_s, "wall_time_s", true);
  if (!wallCheck.ok) return wallCheck;

  const pausedCheck = validateFiniteTime(telemetry.paused_time_s, "paused_time_s", false);
  if (!pausedCheck.ok) return pausedCheck;

  const diff = telemetry.difficulty_1_to_5;
  if (diff !== undefined && diff !== null) {
    if (typeof diff !== "number" || !Number.isInteger(diff) || diff < 1 || diff > 5) {
      return { ok: false, error: "telemetry.difficulty_1_to_5 must be null or an integer 1..5." };
    }
  }

  const notes = telemetry.notes;
  if (notes !== undefined && notes !== null) {
    if (typeof notes !== "string" || notes.length > 2000) {
      return { ok: false, error: "telemetry.notes must be a string <= 2000 characters." };
    }
  }

  return { ok: true };
}

export async function onRequestPost(context) {
  const db = context.env?.DB;
  if (!db) {
    return jsonResponse({ error: "Database binding DB is not configured." }, 503);
  }

  let rawText;
  try {
    rawText = await context.request.text();
  } catch {
    return jsonResponse({ error: "Failed to read request body." }, 400);
  }

  const byteLength = new TextEncoder().encode(rawText).byteLength;
  if (byteLength > MAX_BODY_BYTES) {
    return jsonResponse(
      { error: `Payload size (${byteLength} bytes) exceeds ${MAX_BODY_BYTES} byte limit.` },
      413
    );
  }

  let body;
  try {
    body = JSON.parse(rawText);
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

  const quoteId = typeof body.quote_id === "string" ? body.quote_id.trim() : "";
  if (!quoteId || quoteId.length > 128) {
    return jsonResponse({ error: "quote_id must be a non-empty string <= 128 characters." }, 400);
  }

  const shippingCheck = validateShippingCost(body.shipping_cost);
  if (!shippingCheck.ok) {
    return jsonResponse({ error: shippingCheck.error }, 400);
  }

  const itemsCheck = validateItems(body.items);
  if (!itemsCheck.ok) {
    return jsonResponse({ error: itemsCheck.error }, 400);
  }

  const telemetryCheck = validateTelemetry(body.telemetry);
  if (!telemetryCheck.ok) {
    return jsonResponse({ error: telemetryCheck.error }, 400);
  }

  const participantRow = await db
    .prepare("SELECT quote_order_json FROM participants WHERE participant_id = ?")
    .bind(participantId)
    .first();

  if (!participantRow) {
    return jsonResponse({ error: "Unknown participant_id." }, 404);
  }

  let quoteOrder;
  try {
    quoteOrder = JSON.parse(participantRow.quote_order_json);
  } catch {
    quoteOrder = [];
  }
  if (!Array.isArray(quoteOrder) || !quoteOrder.includes(quoteId)) {
    return jsonResponse({ error: `quote_id is not assigned to participant: ${quoteId}` }, 400);
  }

  const submittedAtUtc = new Date().toISOString();
  const info = await db
    .prepare(
      `INSERT OR IGNORE INTO submissions (
        participant_id, quote_id, shipping_cost_raw,
        items_json, telemetry_json, submitted_at_utc
      ) VALUES (?, ?, ?, ?, ?, ?)`
    )
    .bind(
      participantId,
      quoteId,
      shippingCheck.value,
      JSON.stringify(body.items),
      JSON.stringify(body.telemetry),
      submittedAtUtc
    )
    .run();

  const duplicate = (info?.meta?.changes ?? 0) === 0;

  const subRes = await db
    .prepare("SELECT quote_id FROM submissions WHERE participant_id = ? ORDER BY id ASC")
    .bind(participantId)
    .all();

  const completedQuoteIds = (Array.isArray(subRes?.results) ? subRes.results : []).map(
    (row) => row.quote_id
  );
  const completedSet = new Set(completedQuoteIds);
  const completedCount = quoteOrder.filter((qid) => completedSet.has(qid)).length;
  const total = quoteOrder.length;

  return jsonResponse(
    {
      ok: true,
      duplicate,
      participant_id: participantId,
      quote_id: quoteId,
      completed_quote_ids: completedQuoteIds,
      completed: completedCount,
      total,
      done: total > 0 && completedCount >= total,
    },
    200
  );
}
