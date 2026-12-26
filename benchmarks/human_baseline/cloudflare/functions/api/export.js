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

function constantTimeEqual(a, b) {
  const enc = new TextEncoder();
  const aBytes = enc.encode(a);
  const bBytes = enc.encode(b);
  const maxLen = Math.max(aBytes.length, bBytes.length);
  let diff = aBytes.length ^ bBytes.length;
  for (let i = 0; i < maxLen; i += 1) {
    const av = i < aBytes.length ? aBytes[i] : 0;
    const bv = i < bBytes.length ? bBytes[i] : 0;
    diff |= av ^ bv;
  }
  return diff === 0;
}

function safeJsonParse(text, fallback) {
  try {
    return JSON.parse(text);
  } catch {
    return fallback;
  }
}

export async function onRequestGet(context) {
  const expectedToken =
    typeof context.env?.EXPORT_TOKEN === "string" ? context.env.EXPORT_TOKEN.trim() : "";
  if (!expectedToken) {
    return jsonResponse({ error: "EXPORT_TOKEN is not configured." }, 503);
  }

  const authHeader = context.request.headers.get("Authorization") || "";
  if (!authHeader.startsWith("Bearer ")) {
    return jsonResponse({ error: "Unauthorized." }, 401);
  }
  const providedToken = authHeader.slice("Bearer ".length).trim();
  if (!providedToken || !constantTimeEqual(providedToken, expectedToken)) {
    return jsonResponse({ error: "Unauthorized." }, 401);
  }

  const db = context.env?.DB;
  if (!db) {
    return jsonResponse({ error: "Database binding DB is not configured." }, 503);
  }

  const participantsRes = await db
    .prepare(
      `SELECT participant_id, cohort_code, experience_level, input_setup,
              device_class, viewport_w, viewport_h, consent_given,
              quote_order_json, created_at_utc
       FROM participants
       ORDER BY created_at_utc ASC, participant_id ASC`
    )
    .all();

  const submissionsRes = await db
    .prepare(
      `SELECT id, participant_id, quote_id, shipping_cost_raw,
              items_json, telemetry_json, submitted_at_utc
       FROM submissions
       ORDER BY id ASC`
    )
    .all();

  const participants = (Array.isArray(participantsRes?.results) ? participantsRes.results : []).map(
    (row) => ({
      participant_id: row.participant_id,
      cohort_code: row.cohort_code,
      experience_level: row.experience_level,
      input_setup: row.input_setup,
      device_class: row.device_class,
      viewport_w: row.viewport_w,
      viewport_h: row.viewport_h,
      consent_given: row.consent_given,
      quote_order: safeJsonParse(row.quote_order_json, []),
      created_at_utc: row.created_at_utc,
    })
  );

  const submissions = (Array.isArray(submissionsRes?.results) ? submissionsRes.results : []).map(
    (row) => ({
      id: row.id,
      participant_id: row.participant_id,
      quote_id: row.quote_id,
      shipping_cost_raw: row.shipping_cost_raw ?? null,
      items: safeJsonParse(row.items_json, []),
      telemetry: safeJsonParse(row.telemetry_json, {}),
      submitted_at_utc: row.submitted_at_utc,
    })
  );

  return jsonResponse(
    {
      exported_at_utc: new Date().toISOString(),
      participant_count: participants.length,
      submission_count: submissions.length,
      participants,
      submissions,
    },
    200
  );
}
