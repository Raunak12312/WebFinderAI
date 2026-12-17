"""Safe, read-only web access for the model's tools.

The model decides which URLs to open, so every request is checked first:

* only http and https
* the host must resolve to public internet addresses: localhost, private networks
  (192.168.x.x, 10.x.x.x…), link-local (cloud metadata at 169.254.169.254) and other reserved
  ranges are blocked, so the model cannot reach your router or other machines on your network
* every redirect hop is checked the same way
* responses are capped in size and time
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable
from dataclasses import dataclass

import httpx

USER_AGENT = "Mozilla/5.0 (compatible; WebFinderAI/0.1; local research assistant)"
MAX_BYTES = 2_000_000
MAX_REDIRECTS = 5
TIMEOUT = httpx.Timeout(15.0, connect=8.0)

Resolver = Callable[[str], list[str]]


class BlockedURL(ValueError):
    """The URL is not allowed (scheme, private address…)."""


def system_resolver(host: str) -> list[str]:
    try:
        return sorted({info[4][0] for info in socket.getaddrinfo(host, None)})
    except socket.gaierror as exc:
        raise BlockedURL(f"cannot resolve {host}") from exc


def check_url(url: str, resolver: Resolver = system_resolver) -> httpx.URL:
    """Raise BlockedURL unless *url* is http(s) and its host resolves only to public addresses."""
    try:
        parsed = httpx.URL(url)
    except (httpx.InvalidURL, TypeError) as exc:
        raise BlockedURL(f"invalid URL: {url!r}") from exc
    if parsed.scheme not in ("http", "https"):
        raise BlockedURL(f"only http and https URLs are allowed, not {parsed.scheme or 'none'}")
    host = parsed.host
    if not host:
        raise BlockedURL("URL has no host")
    try:
        addresses = [host] if ipaddress.ip_address(host) else []
    except ValueError:
        addresses = resolver(host)
    if not addresses:
        raise BlockedURL(f"cannot resolve {host}")
    for address in addresses:
        ip = ipaddress.ip_address(address.split("%")[0])
        if not ip.is_global or ip.is_multicast:
            raise BlockedURL(f"{host} points to a private or local address ({ip}); only public sites are allowed")
    return parsed


@dataclass
class Page:
    url: str  # final URL after redirects
    status: int
    content_type: str
    text: str
    truncated: bool


def fetch(
    url: str,
    client: httpx.Client,
    resolver: Resolver = system_resolver,
    max_bytes: int = MAX_BYTES,
) -> Page:
    """GET a public web page, following redirects safely and reading at most *max_bytes*."""
    current = check_url(url, resolver)
    for _ in range(MAX_REDIRECTS + 1):
        with client.stream("GET", current, follow_redirects=False) as response:
            if response.is_redirect:
                location = response.headers.get("location")
                if not location:
                    raise BlockedURL("redirect without a location")
                current = check_url(str(current.join(location)), resolver)
                continue
            chunks, size, truncated = [], 0, False
            for chunk in response.iter_bytes():
                chunks.append(chunk)
                size += len(chunk)
                if size >= max_bytes:
                    truncated = True
                    break
            body = b"".join(chunks)[:max_bytes]
            encoding = response.encoding or "utf-8"
            return Page(
                url=str(current),
                status=response.status_code,
                content_type=response.headers.get("content-type", "").split(";")[0].strip().lower(),
                text=body.decode(encoding, errors="replace"),
                truncated=truncated,
            )
    raise BlockedURL(f"too many redirects (more than {MAX_REDIRECTS})")


def make_client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": USER_AGENT, "Accept-Language": "en;q=0.9"},
        timeout=TIMEOUT,
        transport=transport,
    )
