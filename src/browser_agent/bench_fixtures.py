"""The fixture corpus for the computer-use bench, in-package.

Ported from ``scripts/laya_pick_bench.py`` (which stays the upstream definition
the picker was chosen on; a test asserts the two agree so they cannot drift).
Each fixture is a tiny page with one known-correct target: ``expect_any``
markers appear in the candidate's visible text, aria-label, placeholder or
href. It is the same 18 items the spike measured (DOM 18/18, OCR 12/18, VLM
13/18), so the hub's bench numbers are comparable to those baselines.
"""

from __future__ import annotations

import dataclasses

#: Same bases as ``recipes/_candidates.py`` — duplicated rather than imported
#: to keep this module free of Playwright imports (it is data).
CLICK_BASE = (
    "a[href], button, summary, input, [onclick], "
    "[role='button'], [role='link'], [role='menuitem'], [role='tab'], "
    "[role='option'], [role='checkbox'], [role='radio'], [role='switch'], "
    "[role='treeitem']"
)
TYPE_BASE = "input, textarea, [contenteditable='true'], [role='textbox'], [role='searchbox']"


@dataclasses.dataclass
class Fixture:
    name: str
    goal: str
    html: str
    base: str
    expect_any: list[str]

    @property
    def mode(self) -> str:
        return "type" if self.base == TYPE_BASE else "click"


def _page(title: str, body: str) -> str:
    return f"<html><head><title>{title}</title></head><body>{body}</body></html>"


_NAV = (
    '<nav><a href="/">Home</a> <a href="/about">About</a> '
    '<a href="/pricing">Pricing</a> <a href="/contact">Contact</a></nav>'
)

_ORDER_FORM = (
    "<form>"
    '<button type="button">Save draft</button> '
    '<button type="button">Cancel</button> '
    '<button type="submit">Submit order</button> '
    '<button type="button">Delete order</button>'
    "</form>"
)

_LOGIN_FORM = (
    "<form>"
    '<input type="email" placeholder="Email address" name="email"> '
    '<input type="password" placeholder="Password" name="password"> '
    "<button>Sign in</button>"
    "</form>"
)


FIXTURES = [
    Fixture(
        "example-more-info",
        "learn more about example domains",
        _page(
            "Example Domain",
            "<h1>Example Domain</h1>"
            "<p>This domain is for use in illustrative examples in documents.</p>"
            '<p><a href="https://www.iana.org/domains/example">More information...</a></p>',
        ),
        CLICK_BASE,
        ["More information"],
    ),
    Fixture("nav-pricing", "open the pricing page", _page("Welcome", _NAV), CLICK_BASE, ["Pricing"]),
    Fixture("nav-about", "read about the company", _page("Welcome", _NAV), CLICK_BASE, ["About"]),
    Fixture(
        "order-submit",
        "place the order",
        _page("Checkout", f"<h1>Checkout</h1>{_ORDER_FORM}"),
        CLICK_BASE,
        ["Submit order"],
    ),
    Fixture(
        "order-cancel",
        "cancel and go back",
        _page("Checkout", f"<h1>Checkout</h1>{_ORDER_FORM}"),
        CLICK_BASE,
        ["Cancel"],
    ),
    Fixture(
        "hero-signup",
        "create a new account",
        _page(
            "Build faster",
            '<header><a href="/login">Log in</a></header>'
            "<section><h1>Build faster</h1><p>Ship your project in minutes.</p>"
            '<a class="cta" href="/signup">Sign up free</a></section>',
        ),
        CLICK_BASE,
        ["Sign up free", "/signup"],
    ),
    Fixture(
        "docs-changelog",
        "see what changed between versions",
        _page(
            "Documentation",
            "<h1>Documentation</h1><ul>"
            '<li><a href="/docs/install">Installation</a></li>'
            '<li><a href="/docs/usage">Usage</a></li>'
            '<li><a href="/docs/api">API Reference</a></li>'
            '<li><a href="/docs/changelog">Changelog</a></li>'
            "</ul>",
        ),
        CLICK_BASE,
        ["Changelog"],
    ),
    Fixture(
        "close-dialog",
        "close the dialog without saving",
        _page(
            "Settings",
            '<div class="dialog"><h2>Settings</h2><p>Preferences panel</p>'
            '<button aria-label="Close dialog">×</button>'
            '<button aria-label="Save preferences">Save</button></div>',
        ),
        CLICK_BASE,
        ["Close dialog"],
    ),
    Fixture(
        "icon-settings",
        "open account settings",
        _page(
            "Dashboard",
            '<header><a href="/">⌂</a> <a href="/settings">⚙</a> <a href="/mail">✉</a></header>'
            "<h1>Dashboard</h1><p>Overview of your workspace.</p>",
        ),
        CLICK_BASE,
        ["settings"],
    ),
    Fixture(
        "buy-any-widget",
        "buy a widget",
        _page(
            "Shop",
            "<h1>Shop</h1>"
            "<div><button>Buy</button><p>Widget A, blue</p></div>"
            "<div><button>Buy</button><p>Widget B, red</p></div>",
        ),
        CLICK_BASE,
        ["Buy"],
    ),
    Fixture(
        "pagination-next",
        "go to the next page of results",
        _page(
            "Search results",
            "<h1>Search results</h1><p>results 11-20 of 340</p>"
            '<div><a href="/s?page=1">‹ Prev</a> <a href="/s?page=3">Next ›</a></div>',
        ),
        CLICK_BASE,
        ["Next"],
    ),
    Fixture(
        "cookie-accept",
        "accept all cookies",
        _page(
            "News",
            "<h1>News</h1><p>Today's headlines from around the region.</p>"
            '<div class="consent"><p>We use cookies</p>'
            "<button>Settings</button> <button>Reject all</button> <button>Accept all</button></div>",
        ),
        CLICK_BASE,
        ["Accept all"],
    ),
    Fixture(
        "plan-team",
        "select the Team plan",
        _page(
            "Pricing",
            "<h1>Pricing</h1>"
            "<div><h2>Free</h2><button>Choose Free</button></div>"
            "<div><h2>Pro</h2><button>Choose Pro</button></div>"
            "<div><h2>Team</h2><button>Choose Team</button></div>",
        ),
        CLICK_BASE,
        ["Team"],
    ),
    Fixture(
        "download-report",
        "download the quarterly report",
        _page(
            "Q3 Report",
            "<h1>Q3 Report</h1><p>Long analysis of the quarter's results and outlook.</p>"
            "<button>Share</button> <button>Print</button> "
            '<a href="/reports/q3.pdf">Download report (PDF)</a>',
        ),
        CLICK_BASE,
        ["Download report"],
    ),
    Fixture(
        "login-email",
        "enter the email address",
        _page("Sign in", f"<h1>Sign in</h1>{_LOGIN_FORM}"),
        TYPE_BASE,
        ["Email address"],
    ),
    Fixture(
        "login-password",
        "type the password",
        _page("Sign in", f"<h1>Sign in</h1>{_LOGIN_FORM}"),
        TYPE_BASE,
        ["Password"],
    ),
    Fixture(
        "search-products",
        "search for running shoes",
        _page(
            "Store",
            "<h1>Store</h1>"
            '<input type="search" placeholder="Search products"> '
            '<input type="email" placeholder="Newsletter email"> '
            "<button>Subscribe</button>",
        ),
        TYPE_BASE,
        ["Search products"],
    ),
    Fixture(
        "comment-box",
        "write a comment",
        _page(
            "Article",
            "<h1>Article</h1><p>Body text of the article being discussed.</p>"
            '<input placeholder="Your name"> '
            '<textarea placeholder="Write a comment"></textarea> '
            "<button>Post</button>",
        ),
        TYPE_BASE,
        ["Write a comment"],
    ),
]
