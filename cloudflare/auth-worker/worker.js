/**
 * MarketTrend Forecaster - Cloudflare Auth & OTP Worker
 * =====================================================
 * Endpoints:
 *   GET  /health            -> Service health check
 *   POST /turnstile/verify  -> Verify Cloudflare Turnstile token
 *   POST /otp/send          -> Send 6-digit OTP email (via Resend API)
 */

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json",
      "Cache-Control": "no-store",
    },
  });
}

function isAuthorized(request, env) {
  if (!env.AUTH_API_KEY) {
    return true;
  }
  const authHeader = request.headers.get("Authorization") || "";
  return authHeader === `Bearer ${env.AUTH_API_KEY}`;
}

async function handleTurnstileVerify(request, env) {
  if (!env.TURNSTILE_SECRET_KEY) {
    return jsonResponse({ ok: false, success: false, error: "TURNSTILE_SECRET_KEY is not set in Worker secrets." }, 500);
  }
  const body = await request.json();
  const token = (body.token || "").trim();
  if (!token) {
    return jsonResponse({ ok: false, success: false, error: "Missing Turnstile token." }, 400);
  }

  const formData = new URLSearchParams();
  formData.set("secret", env.TURNSTILE_SECRET_KEY);
  formData.set("response", token);
  if (body.remoteip) {
    formData.set("remoteip", body.remoteip);
  }

  const cfResp = await fetch("https://challenges.cloudflare.com/turnstile/v0/siteverify", {
    method: "POST",
    body: formData,
  });
  const cfData = await cfResp.json();
  return jsonResponse(cfData, cfData.success ? 200 : 400);
}

async function handleSendOtp(request, env) {
  if (!env.RESEND_API_KEY || !env.FROM_EMAIL) {
    return jsonResponse(
      { ok: false, error: "RESEND_API_KEY and FROM_EMAIL must be configured in Worker secrets." },
      500
    );
  }

  const body = await request.json();
  const email = (body.email || "").trim().toLowerCase();
  const otp = (body.otp || "").trim();
  const purpose = body.purpose === "signup" ? "Sign Up" : "Sign In";
  const expiresMinutes = Number(body.expires_minutes || 10);
  const appName = body.app_name || "MarketTrend Forecaster";

  if (!email || !otp) {
    return jsonResponse({ ok: false, error: "Both email and otp are required." }, 400);
  }

  const html = `
    <div style="font-family: Inter, Arial, sans-serif; max-width: 480px; margin: 0 auto; padding: 24px; border: 1px solid #E2E8F0; border-radius: 12px;">
      <h2 style="margin: 0 0 8px; color: #0F172A;">${appName}</h2>
      <p style="margin: 0 0 16px; color: #475569;">${purpose} Email Verification</p>
      <div style="background: #F8FAFC; border: 1px dashed #94A3B8; border-radius: 8px; padding: 16px; text-align: center; margin-bottom: 16px;">
        <span style="font-size: 30px; font-weight: 800; letter-spacing: 6px; color: #0F172A;">${otp}</span>
      </div>
      <p style="margin: 0; color: #334155; font-size: 13px;">
        Use this 6-digit OTP to finish your ${purpose.toLowerCase()}. Expires in ${expiresMinutes} minutes.
      </p>
    </div>
  `;

  const emailResp = await fetch("https://api.resend.com/emails", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${env.RESEND_API_KEY}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      from: env.FROM_EMAIL,
      to: [email],
      subject: `${otp} is your ${appName} ${purpose} OTP`,
      html,
    }),
  });

  const emailData = await emailResp.json();
  if (!emailResp.ok) {
    return jsonResponse(
      { ok: false, error: emailData.message || "Email provider rejected request." },
      emailResp.status
    );
  }

  return jsonResponse({ ok: true, id: emailData.id || null });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (request.method === "GET" && url.pathname === "/health") {
      return jsonResponse({
        ok: true,
        service: "markettrend-auth-worker",
        turnstile_configured: Boolean(env.TURNSTILE_SECRET_KEY),
        email_configured: Boolean(env.RESEND_API_KEY && env.FROM_EMAIL),
      });
    }

    if (!isAuthorized(request, env)) {
      return jsonResponse({ ok: false, error: "Unauthorized" }, 401);
    }

    if (request.method === "POST" && url.pathname === "/turnstile/verify") {
      return handleTurnstileVerify(request, env);
    }

    if (request.method === "POST" && url.pathname === "/otp/send") {
      return handleSendOtp(request, env);
    }

    return jsonResponse({ ok: false, error: "Not found" }, 404);
  },
};
