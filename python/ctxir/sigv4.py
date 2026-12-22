"""Zero-dependency pure-stdlib AWS Signature Version 4 (SigV4) request signer.

Used by `ProviderEndpoint.bedrock(...)` to sign AWS Bedrock Converse HTTP requests
without requiring `boto3` or `botocore`.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import hmac
import urllib.parse


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _signing_key(secret_key: str, date_stamp: str, region: str, service: str) -> bytes:
    k_date = _hmac_sha256(("AWS4" + secret_key).encode("utf-8"), date_stamp)
    k_region = _hmac_sha256(k_date, region)
    k_service = _hmac_sha256(k_region, service)
    return _hmac_sha256(k_service, "aws4_request")


def sign_aws_sigv4(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes,
    *,
    access_key_id: str,
    secret_access_key: str,
    region: str,
    service: str = "bedrock",
    session_token: str | None = None,
    amz_date: str | None = None,
) -> dict[str, str]:
    """Return a new headers dict signed with AWS SigV4 (`Authorization`, `x-amz-date`, `x-amz-content-sha256`)."""
    parsed = urllib.parse.urlsplit(url)
    host = parsed.netloc
    canonical_uri = urllib.parse.quote(urllib.parse.unquote(parsed.path or "/"), safe="/-_.~")
    query_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    query_pairs.sort()
    canonical_querystring = "&".join(
        f"{urllib.parse.quote(k, safe='-_.~')}={urllib.parse.quote(v, safe='-_.~')}"
        for k, v in query_pairs
    )

    if amz_date is None:
        now = _dt.datetime.now(_dt.timezone.utc)
        amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = amz_date[:8]

    payload_hash = hashlib.sha256(body).hexdigest()

    out_headers = dict(headers)
    lower_map: dict[str, str] = {k.lower(): v.strip() for k, v in out_headers.items()}
    lower_map["host"] = host
    lower_map["x-amz-date"] = amz_date
    lower_map["x-amz-content-sha256"] = payload_hash
    if session_token:
        lower_map["x-amz-security-token"] = session_token

    signed_keys = sorted(lower_map.keys())
    canonical_headers = "".join(f"{k}:{lower_map[k]}\n" for k in signed_keys)
    signed_headers = ";".join(signed_keys)

    canonical_request = "\n".join(
        [
            method.upper(),
            canonical_uri,
            canonical_querystring,
            canonical_headers,
            signed_headers,
            payload_hash,
        ]
    )

    algorithm = "AWS4-HMAC-SHA256"
    credential_scope = f"{date_stamp}/{region}/{service}/aws4_request"
    string_to_sign = "\n".join(
        [
            algorithm,
            amz_date,
            credential_scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        ]
    )

    key = _signing_key(secret_access_key, date_stamp, region, service)
    signature = hmac.new(key, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

    authorization = (
        f"{algorithm} Credential={access_key_id}/{credential_scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )

    out_headers["host"] = host
    out_headers["x-amz-date"] = amz_date
    out_headers["x-amz-content-sha256"] = payload_hash
    if session_token:
        out_headers["x-amz-security-token"] = session_token
    out_headers["authorization"] = authorization
    return out_headers


__all__ = ["sign_aws_sigv4"]
