# Cloudflare Auth & OTP Worker

This Cloudflare Worker connects **MarketTrend Forecaster** authentication to Cloudflare for:
1. **Cloudflare Turnstile** server-side token verification (`POST /turnstile/verify`)
2. **Email OTP Delivery** (`POST /otp/send`) via Resend

## Quick Setup

1. Install dependencies / login to Cloudflare Wrangler:
   ```bash
   npx wrangler login
   ```
2. Set Worker secrets inside `gold_silver_inr_forecast/cloudflare/auth-worker`:
   ```bash
   npx wrangler secret put AUTH_API_KEY
   npx wrangler secret put TURNSTILE_SECRET_KEY
   npx wrangler secret put RESEND_API_KEY
   npx wrangler secret put FROM_EMAIL
   ```
3. Deploy the Worker:
   ```bash
   npx wrangler deploy
   ```
4. Copy `.env.example` to `.env` in `gold_silver_inr_forecast/` and fill in:
   - `CLOUDFLARE_TURNSTILE_SITE_KEY`
   - `CLOUDFLARE_TURNSTILE_SECRET_KEY` (optional if handled by Worker)
   - `CLOUDFLARE_AUTH_WORKER_URL` (your deployed `https://...workers.dev` URL)
   - `CLOUDFLARE_AUTH_API_KEY` (same secret set in `AUTH_API_KEY`)
