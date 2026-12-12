#!/usr/bin/env python3
"""
cdp_pubscholar.py
=================
Pure-Python standard-library Chrome DevTools Protocol (CDP) client for executing
public academic literature searches on CAS PubScholar (https://pubscholar.cn/)
via a local headless Chromium/Chrome debugging endpoint (`127.0.0.1:9222`).

Strict Compliance Rules:
  - Connects ONLY to `http://127.0.0.1:9222` when running on the host.
  - Checks every rendered page for CAPTCHA / slider / human-verification / login
    gates. If ANY challenge is detected, execution halts immediately without
    clicking or interacting, returning `status="human_verification_gate"`.
  - Closes all temporary browser tabs in a `finally:` block.
"""

from __future__ import annotations

import base64
import json
import os
import re
import socket
import struct
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests

CDP_DEFAULT_HOST = "127.0.0.1"
CDP_DEFAULT_PORT = 9222
_LOCAL_NO_PROXY = {"http": None, "https": None}

CAPTCHA_PATTERNS = re.compile(
    r"人机验证|人机校验|滑动验证|拖动滑块|安全验证|请完成验证|图形验证码|访问过于频繁|"
    r"verify you are human|security verification|cloudflare turnstile|geetest|recaptcha|hcaptcha",
    re.I,
)


class MinimalCDPWebSocket:
    """Minimal RFC 6455 WebSocket client over localhost TCP using Python stdlib only."""

    def __init__(self, ws_url: str, timeout: float = 25.0) -> None:
        parsed = urlparse(ws_url)
        host = parsed.hostname or CDP_DEFAULT_HOST
        port = parsed.port or CDP_DEFAULT_PORT
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query

        self.sock = socket.create_connection((host, port), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        handshake = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(handshake.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("CDP WebSocket handshake closed prematurely")
            buf += chunk
        header_part, self._rx_buf = buf.split(b"\r\n\r\n", 1)
        if b"101" not in header_part.splitlines()[0]:
            raise ConnectionError(f"CDP WebSocket upgrade failed: {header_part[:120]!r}")
        self._msg_id = 0
        self.events: List[Dict[str, Any]] = []

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass

    def _recv_exact(self, n: int) -> bytes:
        while len(self._rx_buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("CDP WebSocket EOF while reading frame")
            self._rx_buf += chunk
        out, self._rx_buf = self._rx_buf[:n], self._rx_buf[n:]
        return out

    def _recv_frame(self) -> Tuple[int, bytes]:
        b1, b2 = self._recv_exact(2)
        opcode = b1 & 0x0F
        masked = bool(b2 & 0x80)
        length = b2 & 0x7F
        if length == 126:
            (length,) = struct.unpack("!H", self._recv_exact(2))
        elif length == 127:
            (length,) = struct.unpack("!Q", self._recv_exact(8))
        mask_key = self._recv_exact(4) if masked else b""
        payload = self._recv_exact(length)
        if masked:
            payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        return opcode, payload

    def _send_text(self, text: str) -> None:
        raw = text.encode("utf-8")
        mask_key = os.urandom(4)
        header = bytearray([0x81])
        n = len(raw)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", n))
        masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(raw))
        self.sock.sendall(bytes(header) + mask_key + masked)

    def call(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._msg_id += 1
        target_id = self._msg_id
        payload = json.dumps({"id": target_id, "method": method, "params": params or {}})
        self._send_text(payload)
        while True:
            opcode, data = self._recv_frame()
            if opcode == 0x8:
                raise ConnectionError("CDP WebSocket closed by browser")
            if opcode == 0x9:
                mask_key = os.urandom(4)
                masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(data))
                self.sock.sendall(bytes([0x8A, 0x80 | len(data)]) + mask_key + masked)
                continue
            if opcode in (0x1, 0x0):
                msg = json.loads(data.decode("utf-8", errors="replace"))
                if msg.get("id") == target_id:
                    if "error" in msg:
                        raise RuntimeError(f"CDP {method} error: {msg['error']}")
                    return msg.get("result") or {}
                if "method" in msg:
                    self.events.append(msg)

    def eval_js(self, expression: str) -> Any:
        res = self.call(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": True,
            },
        )
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return (res.get("result") or {}).get("value")


def check_cdp_available(cdp_http: str = "http://127.0.0.1:9222") -> bool:
    try:
        r = requests.get(f"{cdp_http}/json/version", timeout=3, proxies=_LOCAL_NO_PROXY)
        return r.status_code == 200 and "webSocketDebuggerUrl" in r.json()
    except Exception:
        return False


def _list_cdp_tabs(cdp_http: str = "http://127.0.0.1:9222") -> List[Dict[str, Any]]:
    r = requests.get(f"{cdp_http}/json/list", timeout=5, proxies=_LOCAL_NO_PROXY)
    r.raise_for_status()
    return [t for t in r.json() if t.get("type") == "page"]


def _open_cdp_tab(cdp_http: str = "http://127.0.0.1:9222") -> Dict[str, Any]:
    r = requests.put(
        f"{cdp_http}/json/new?about:blank", timeout=8, proxies=_LOCAL_NO_PROXY
    )
    if r.status_code != 200:
        r = requests.get(
            f"{cdp_http}/json/new?about:blank", timeout=8, proxies=_LOCAL_NO_PROXY
        )
    r.raise_for_status()
    return r.json()


def _close_cdp_tab(tab_id: str, cdp_http: str = "http://127.0.0.1:9222") -> None:
    try:
        requests.get(
            f"{cdp_http}/json/close/{tab_id}", timeout=5, proxies=_LOCAL_NO_PROXY
        )
    except Exception:
        pass


JS_SET_QUERY_AND_FOCUS = r"""
(queryText) => {
  const els = Array.from(document.querySelectorAll(
    'input:not([readonly]):not([disabled]):not([type="hidden"]):not([type="checkbox"]):not([type="radio"]), textarea:not([readonly]):not([disabled])'
  ));
  const vis = els.filter(el => {
    const r = el.getBoundingClientRect();
    return r.width > 120 && r.height > 18;
  });
  // Sort widest editable search bar first, preferring placeholders mentioning 检索/搜索/关键词/Search
  vis.sort((a, b) => {
    const pa = /检索|搜索|关键词|search|发现|提问|文献/i.test(a.placeholder || '') ? 10000 : 0;
    const pb = /检索|搜索|关键词|search|发现|提问|文献/i.test(b.placeholder || '') ? 10000 : 0;
    return (pb + b.getBoundingClientRect().width) - (pa + a.getBoundingClientRect().width);
  });
  if (!vis.length) return {ok: false, count: els.length};
  const inp = vis[0];
  inp.focus();
  const proto = inp.tagName === 'TEXTAREA' ? window.HTMLTextAreaElement.prototype : window.HTMLInputElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
  if (setter) {
    setter.call(inp, queryText);
  } else {
    inp.value = queryText;
  }
  if (inp._valueTracker) {
    inp._valueTracker.setValue('');
  }
  inp.dispatchEvent(new InputEvent('input', {bubbles: true, data: queryText, inputType: 'insertText'}));
  inp.dispatchEvent(new Event('change', {bubbles: true}));
  const r = inp.getBoundingClientRect();
  return {
    ok: true,
    tag: inp.tagName,
    currentVal: inp.value,
    placeholder: inp.placeholder || '',
    width: Math.round(r.width),
    x: Math.round(r.left + r.width / 2),
    y: Math.round(r.top + r.height / 2)
  };
}
"""

JS_CLICK_EXACT_SEARCH_BTN = r"""
() => {
  // 1. Click exact "检索" or "搜索" button (avoiding "高级检索"!)
  const candidates = Array.from(document.querySelectorAll('button, span, div, a, i'));
  for (const el of candidates) {
    const txt = (el.innerText || '').trim();
    const r = el.getBoundingClientRect();
    if (r.width > 20 && r.height > 18 && r.width < 200 && (txt === '检索' || txt === '搜索' || txt === 'Search')) {
      el.click();
      return {clicked: txt, x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2)};
    }
  }
  // 2. Fallback on /explore: click magnifying-glass icon/button inside the search bar container
  const inp = document.querySelector('input:not([type="hidden"]):not([type="checkbox"]):not([type="radio"]), textarea');
  if (inp) {
    const box = inp.closest('[class*="search"], .el-input, .el-autocomplete, form') || inp.parentElement?.parentElement;
    if (box) {
      const icons = Array.from(box.querySelectorAll('button, [class*="btn"], [class*="icon"], i, svg')).filter(el => {
        const r = el.getBoundingClientRect();
        return r.width >= 12 && r.height >= 12 && r.left >= inp.getBoundingClientRect().left;
      });
      if (icons.length) {
        const target = icons[icons.length - 1];
        const r = target.getBoundingClientRect();
        if (typeof target.click === 'function') target.click();
        return {clicked: 'search_icon', x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2)};
      }
    }
  }
  return {clicked: null};
}
"""

JS_EXTRACT_RESULTS = r"""
() => {
  const bodyText = (document.body && document.body.innerText) ? document.body.innerText : "";
  let statedHits = 0;
  const hitMatches = [
    bodyText.match(/\b\d+\s*\/\s*([\d,]+)\s*条/),
    bodyText.match(/共\s*([\d,]+)\s*(?:条|篇|个结果)/),
    bodyText.match(/找到[^\n\d]{0,15}([\d,]+)\s*(?:条|篇|个)/),
    bodyText.match(/([\d,]+)\s*条(?:检索)?结果/),
    bodyText.match(/检索结果[^\d]{0,10}([\d,]+)/)
  ];
  for (const m of hitMatches) {
    if (m && m[1]) {
      const val = parseInt(m[1].replace(/,/g, ''), 10) || 0;
      if (val > 0) {
        statedHits = val;
        break;
      }
    }
  }

  // Match both <a href> titles AND Vue SPA clickable title headings/divs inside result cards
  const titleNodes = Array.from(document.querySelectorAll(
    '[class*="result"] [class*="title"], [class*="list"] [class*="title"], [class*="item"] [class*="title"], ' +
    '[class*="paper"] [class*="title"], [class*="article"] [class*="title"], h2, h3, a[href*="/detail"], a[href*="/article"]'
  ));

  const seenTitles = new Set();
  const items = [];
  const skipExact = new Set(["首页", "资源介绍", "学术交流", "智能工具", "领域服务", "关于我们", "高级检索", "新闻动态", "检索历史", "相关推荐"]);

  for (const node of titleNodes) {
    const title = (node.innerText || '').replace(/\s+/g, ' ').trim();
    if (title.length < 7 || title.length > 350 || seenTitles.has(title) || skipExact.has(title)) continue;
    const r = node.getBoundingClientRect();
    if (r.width === 0 && r.height === 0) continue;

    let card = node.closest('[class*="item"], [class*="card"], [class*="result-"], li, article');
    if (!card || (card.innerText || '').length > 4500) {
      card = node.parentElement?.parentElement || node.parentElement;
    }
    const cardText = card ? (card.innerText || '').replace(/\s+/g, ' ').trim() : title;
    if (cardText.length > 4500) continue;

    seenTitles.add(title);
    const doiMatch = cardText.match(/\b(10\.\d{4,9}\/[-._;()/:A-Z0-9]+)\b/i);
    const yearMatch = cardText.match(/\b(19[6-9]\d|20[0-2]\d)\b/);
    let href = "";
    const aEl = node.tagName === 'A' ? node : (node.querySelector('a[href]') || (card && card.querySelector('a[href*="/detail"], a[href*="http"]')));
    if (aEl && aEl.href) href = aEl.href;

    let docType = "期刊论文";
    for (const badge of ["预印本", "学位论文", "会议论文", "专利", "科技报告", "图书", "科学数据", "Preprint"]) {
      if (cardText.includes(badge)) {
        docType = badge;
        break;
      }
    }

    let authors = "";
    let journal = "";
    let abstractText = "";
    if (card) {
      const authorEl = card.querySelector('[class*="author"], [class*="creator"]');
      if (authorEl) authors = (authorEl.innerText || '').replace(/\s+/g, ' ').trim();
      const sourceEl = card.querySelector('[class*="journal"], [class*="source"], [class*="pub"], [class*="venue"]');
      if (sourceEl) journal = (sourceEl.innerText || '').replace(/\s+/g, ' ').trim();
      const absEl = card.querySelector('[class*="abstract"], [class*="summary"], [class*="desc"]');
      if (absEl) abstractText = (absEl.innerText || '').replace(/\s+/g, ' ').trim();
    }
    if (!abstractText) {
      abstractText = cardText.replace(title, '').trim().slice(0, 650);
    }

    items.push({
      title: title,
      authors: authors,
      journal: journal,
      year: yearMatch ? yearMatch[1] : "",
      doi: doiMatch ? doiMatch[1].replace(/[.,;]+$/, '') : "",
      url: href || location.href,
      type: docType,
      abstract: abstractText
    });
  }

  return {
    url: location.href,
    pageTitle: document.title || "",
    statedHits: statedHits || items.length,
    itemCount: items.length,
    bodySnippet: bodyText.slice(0, 600),
    items: items
  };
}
"""

JS_CLICK_NEXT_PAGE = r"""
() => {
  const els = Array.from(document.querySelectorAll('button.btn-next:not([disabled]), li.btn-next:not(.disabled), .el-pagination .btn-next:not([disabled]), a, button'));
  for (const el of els) {
    const t = (el.innerText || el.getAttribute('aria-label') || '').trim();
    const cls = (el.className || '').toString();
    if (cls.includes('disabled') || el.hasAttribute('disabled') || el.getAttribute('aria-disabled') === 'true') continue;
    if (t === '下一页' || t === 'Next' || cls.includes('btn-next')) {
      el.click();
      return true;
    }
  }
  return false;
}
"""


def _extract_items_from_network_json(ws: MinimalCDPWebSocket) -> Tuple[List[Dict[str, Any]], int]:
    """Parse any JSON search payload received via CDP Network events."""
    items: List[Dict[str, Any]] = []
    total_hits = 0
    for ev in list(ws.events):
        if ev.get("method") != "Network.responseReceived":
            continue
        params = ev.get("params") or {}
        resp = params.get("response") or {}
        mime = (resp.get("mimeType") or "").lower()
        url = (resp.get("url") or "").lower()
        if "json" not in mime and "search" not in url and "query" not in url and "retrieve" not in url:
            continue
        req_id = params.get("requestId")
        if not req_id:
            continue
        try:
            body_res = ws.call("Network.getResponseBody", {"requestId": req_id})
            raw_txt = body_res.get("body") or ""
            if body_res.get("base64Encoded"):
                raw_txt = base64.b64decode(raw_txt).decode("utf-8", errors="replace")
            if not raw_txt.strip().startswith("{"):
                continue
            data = json.loads(raw_txt)
        except Exception:
            continue

        # Recursively scan JSON dicts for arrays of academic records (containing title/zhTitle/articleTitle)
        def _walk(node: Any) -> None:
            nonlocal total_hits
            if isinstance(node, dict):
                for tk in ("total", "totalCount", "totalHits", "hitCount", "count"):
                    v = node.get(tk)
                    if isinstance(v, int) and 0 < v < 10_000_000:
                        total_hits = max(total_hits, v)
                # Check if node itself looks like a bibliographic record
                t = (
                    node.get("title")
                    or node.get("zhTitle")
                    or node.get("articleTitle")
                    or node.get("paperTitle")
                    or node.get("name")
                )
                if isinstance(t, str) and len(t.strip()) >= 7 and any(
                    k in node
                    for k in (
                        "authors", "author", "creator", "journal", "publishYear",
                        "pubYear", "year", "doi", "abstract", "summary", "source",
                    )
                ):
                    clean_t = re.sub(r"<[^>]+>", "", t).strip()
                    au_val = node.get("authors") or node.get("author") or node.get("creator") or ""
                    if isinstance(au_val, list):
                        au_str = "; ".join(
                            (str(x.get("name") or x.get("zhName") or x.get("authorName") or ""))
                            if isinstance(x, dict)
                            else str(x)
                            for x in au_val
                        )
                    else:
                        au_str = str(au_val)
                    j_val = (
                        node.get("journal")
                        or node.get("journalName")
                        or node.get("source")
                        or node.get("publicationTitle")
                        or ""
                    )
                    if isinstance(j_val, dict):
                        j_val = j_val.get("name") or j_val.get("title") or ""
                    yr_val = str(
                        node.get("publishYear")
                        or node.get("pubYear")
                        or node.get("year")
                        or node.get("publishDate")
                        or ""
                    )[:4]
                    doi_val = str(node.get("doi") or node.get("DOI") or "")
                    abs_val = re.sub(
                        r"<[^>]+>",
                        "",
                        str(node.get("abstract") or node.get("zhAbstract") or node.get("summary") or ""),
                    ).strip()
                    rid = str(node.get("id") or node.get("articleId") or node.get("docId") or "")
                    items.append(
                        {
                            "title": clean_t,
                            "authors": re.sub(r"<[^>]+>", "", au_str).strip("; "),
                            "journal": re.sub(r"<[^>]+>", "", str(j_val)).strip(),
                            "year": yr_val if yr_val.isdigit() else "",
                            "doi": doi_val,
                            "url": str(node.get("url") or node.get("detailUrl") or (f"https://pubscholar.cn/detail/{rid}" if rid else "")),
                            "type": str(node.get("resourceType") or node.get("docType") or node.get("type") or "期刊论文"),
                            "abstract": abs_val[:1200],
                        }
                    )
                    return
                for val in node.values():
                    _walk(val)
            elif isinstance(node, list):
                for elem in node:
                    _walk(elem)

        _walk(data)
    return items, total_hits


def search_pubscholar_via_cdp(
    query_id: str,
    query_str: str,
    max_pages: int = 2,
    cdp_http: str = "http://127.0.0.1:9222",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    pre_tabs = {t["id"] for t in _list_cdp_tabs(cdp_http)}
    tab = _open_cdp_tab(cdp_http)
    opened_tab_ids = [tab["id"]]
    ws = MinimalCDPWebSocket(tab["webSocketDebuggerUrl"], timeout=30.0)
    collected: List[Dict[str, Any]] = []
    seen_titles: set[str] = set()
    stated_hits = 0
    final_url = "https://pubscholar.cn/"
    pages_fetched = 0

    try:
        ws.call("Page.enable")
        ws.call("Runtime.enable")
        ws.call("Network.enable")
        # Navigate to https://pubscholar.cn/ homepage where the main search input & "检索" button live
        ws.call("Page.navigate", {"url": "https://pubscholar.cn/"})

        # Wait up to 15s for SPA search input to mount
        focus_info: Dict[str, Any] = {}
        for _ in range(30):
            time.sleep(0.5)
            body_txt = ws.eval_js("(document.body && document.body.innerText) || ''") or ""
            if CAPTCHA_PATTERNS.search(body_txt):
                return [], {
                    "status": "human_verification_gate",
                    "stated_hits": 0,
                    "pages": 0,
                    "url": "https://pubscholar.cn/",
                }
            focus_info = (
                ws.eval_js(f"({JS_SET_QUERY_AND_FOCUS})({json.dumps('')})")
                or {}
            )
            if focus_info.get("ok"):
                break

        if not focus_info.get("ok"):
            return [], {
                "status": "spa_input_timeout",
                "stated_hits": 0,
                "pages": 0,
                "url": "https://pubscholar.cn/",
            }

        # Real CDP mouse click on the input field so browser focus is genuinely inside the Vue input
        ix, iy = int(focus_info.get("x", 400)), int(focus_info.get("y", 300))
        for mtype in ("mousePressed", "mouseReleased"):
            ws.call(
                "Input.dispatchMouseEvent",
                {"type": mtype, "x": ix, "y": iy, "button": "left", "clickCount": 1},
            )
        time.sleep(0.15)
        # Also set via native Vue input setter right after mouse click + insertText to guarantee v-model sync
        ws.eval_js(f"({JS_SET_QUERY_AND_FOCUS})({json.dumps(query_str)})")
        time.sleep(0.25)

        # Clear network events prior to triggering search
        ws.events.clear()
        btn_res = ws.eval_js(f"({JS_CLICK_EXACT_SEARCH_BTN})()") or {}
        if btn_res.get("x") and btn_res.get("y"):
            bx, by = int(btn_res["x"]), int(btn_res["y"])
            for mtype in ("mousePressed", "mouseReleased"):
                ws.call(
                    "Input.dispatchMouseEvent",
                    {"type": mtype, "x": bx, "y": by, "button": "left", "clickCount": 1},
                )
        for ev_type in ("rawKeyDown", "keyUp"):
            ws.call(
                "Input.dispatchKeyEvent",
                {
                    "type": ev_type,
                    "windowsVirtualKeyCode": 13,
                    "nativeVirtualKeyCode": 13,
                    "key": "Enter",
                    "code": "Enter",
                },
            )

        # Check if clicking "检索" opened a new browser tab (`target="_blank"`)
        time.sleep(1.5)
        post_tabs = _list_cdp_tabs(cdp_http)
        for pt in post_tabs:
            if pt["id"] not in pre_tabs and pt["id"] not in opened_tab_ids:
                opened_tab_ids.append(pt["id"])
                ws.close()
                ws = MinimalCDPWebSocket(pt["webSocketDebuggerUrl"], timeout=30.0)
                ws.call("Page.enable")
                ws.call("Runtime.enable")
                ws.call("Network.enable")
                break

        extracted: Dict[str, Any] = {}
        for p_idx in range(1, max_pages + 1):
            time.sleep(1.2)
            for _ in range(20):
                time.sleep(0.5)
                body_txt = ws.eval_js("(document.body && document.body.innerText) || ''") or ""
                if CAPTCHA_PATTERNS.search(body_txt):
                    return collected, {
                        "status": "human_verification_gate",
                        "stated_hits": stated_hits,
                        "pages": pages_fetched,
                        "url": final_url,
                    }
                extracted = ws.eval_js(f"({JS_EXTRACT_RESULTS})()") or {}
                sh = int(extracted.get("statedHits", 0))
                if (
                    extracted.get("itemCount", 0) > 0
                    and 0 < sh < 500_000
                ) or "暂无" in body_txt or "0 / 0 条" in body_txt:
                    time.sleep(0.8)
                    extracted = ws.eval_js(f"({JS_EXTRACT_RESULTS})()") or extracted
                    break

            pages_fetched += 1
            final_url = extracted.get("url", final_url)

            # Combine network JSON records (highest fidelity!) with DOM fallback records
            net_items, net_total = _extract_items_from_network_json(ws)
            if p_idx == 1:
                dom_sh = int(extracted.get("statedHits", 0))
                if 0 < dom_sh < 500_000:
                    stated_hits = dom_sh
                elif 0 < net_total < 500_000:
                    stated_hits = net_total
                else:
                    stated_hits = 0

            new_on_page = 0
            for it in net_items + (extracted.get("items") or []):
                t = (it.get("title") or "").strip()
                if t and t not in seen_titles:
                    seen_titles.add(t)
                    collected.append(it)
                    new_on_page += 1

            if p_idx >= max_pages or new_on_page == 0 or len(collected) >= max(stated_hits, 1):
                break

            ws.events.clear()
            clicked_next = ws.eval_js(f"({JS_CLICK_NEXT_PAGE})()")
            if not clicked_next:
                break
            time.sleep(1.5)

        return collected, {
            "status": "ok_cdp_rendered" if collected else "ok_cdp_zero_or_unparsed",
            "stated_hits": max(stated_hits, len(collected)),
            "pages": pages_fetched,
            "url": final_url,
            "clicked_btn": btn_res.get("clicked"),
            "body_preview": (extracted.get("bodySnippet") or "")[:300],
        }
    finally:
        ws.close()
        for tid in opened_tab_ids:
            _close_cdp_tab(tid, cdp_http)
