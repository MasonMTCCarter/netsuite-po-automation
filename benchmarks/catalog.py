"""Disjoint synthetic vendor, part, PO, and PR catalogs for train and test splits."""

from __future__ import annotations

import random
from dataclasses import dataclass

from faker import Faker

ARCHETYPES: tuple[str, ...] = (
    "digital_pdf",
    "scanned_pdf",
    "multipage_pdf",
    "html_xls",
    "email_txt",
)

TRAIN_VENDORS: tuple[str, ...] = (
    "Aether Industrial Supply Co.",
    "Boreal Precision Components LLC",
    "Cinderblock Electrical & Controls",
    "Driftwood Hardware Distributors",
    "Eastgate Automation Systems",
    "Flintlock Fasteners & Alloys",
    "Granite Peak Sensor Works",
    "Harborline Cabling & Fiber",
    "Ironbridge Pneumatic Group",
    "Juniper Commercial Lighting",
    "Keystone Fluid Handling Inc.",
    "Larkspur Controls & Relays",
    "Meadowbrook Rack & Enclosure",
    "Northwind Industrial Optics",
    "Oakridge Power Distribution",
    "Pinecrest Thermal Solutions",
    "Quarryline Hydraulic Supply",
    "Redwood Instrumentation Ltd.",
    "Silvercreek Wire & Conduit",
    "Timberline Mechanical Parts",
    "Upland Switchgear Wholesale",
    "Valleyview Telemetry Corp.",
    "Westfield Acoustic Panels",
    "Yellowstone Bearings & Drive",
    "Zephyr Enclosure Engineering",
)

TEST_VENDORS: tuple[str, ...] = (
    "Alderwood AV & Broadcast Supply",
    "Birchcrest Motion Control Inc.",
    "Cobalt Mesa Industrial Parts",
    "Duneview Circuit & Terminal",
    "Evergreen Piping & Valves",
    "Foxglove Precision Fastening",
    "Glacier Ridge Power Systems",
    "Highland Signal & Telemetry",
    "Indigo Bay Automation Supply",
    "Jasper Point Electrical Wholesale",
    "Kestrel Fiber & Patchworks",
    "Lindenwood HVAC Controls",
    "Marigold Relay & Breaker Co.",
    "Nimbus Rack Infrastructure",
    "Osprey Industrial Photonics",
    "Prairie Wind Hydraulic Works",
    "Quartzline Bearing & Shaft",
    "Riverbend Conduit & Fittings",
    "Sandstone Instrumentation Co.",
    "Thistlebrook Enclosure Supply",
    "Umberline Mechanical Systems",
    "Veridian Commercial Lighting",
    "Willowbrook Pneumatic Parts",
    "Xylem Drive & Motor Supply",
    "Yarrow Thermal Components LLC",
)

TRAIN_BUYERS: tuple[str, ...] = (
    "Midwest Civic Facilities Group",
    "Heartland University Operations",
    "Prairie State Engineering Labs",
    "Sunflower Municipal Transit",
    "Kaw Valley BioResearch Center",
    "Centennial Manufacturing Holdings",
)

TEST_BUYERS: tuple[str, ...] = (
    "Great Plains Medical Campus",
    "Blue Stem Regional Utilities",
    "Flint Hills Aerospace Park",
    "Chisholm Trail Logistics Hub",
    "Tallgrass Environmental Labs",
    "Plainsview Civic Auditorium",
)

TRAIN_MPN_PREFIXES: tuple[str, ...] = ("AX", "BR", "CT", "DL", "EM", "FN", "GP", "HV", "JX", "KL")
TEST_MPN_PREFIXES: tuple[str, ...] = ("MN", "NP", "PR", "QS", "RT", "SV", "TX", "UV", "WX", "ZN")

TRAIN_MATH_MPNS: tuple[str, ...] = (
    "10-20-30",
    "12-24-48",
    "100-50-AX",
    "24+12-V1",
    "40/20-BR",
    "15-30-CT",
    "8+16-DL",
    "60/12-EM",
)

TEST_MATH_MPNS: tuple[str, ...] = (
    "14-28-42",
    "18-36-72",
    "200-75-MN",
    "36+18-V2",
    "90/30-NP",
    "25-50-QS",
    "16+32-RT",
    "80/16-SV",
)

PRODUCT_NOUNS: tuple[str, ...] = (
    "DIN Rail Power Supply 24VDC",
    "Shielded Cat6A Patch Cable 10ft",
    "Industrial Ethernet Switch 8-Port",
    "NEMA 4X Polycarbonate Enclosure",
    "Optical Isolator Relay Module",
    "Stainless Hex Flange Bolt Kit",
    "Modular Terminal Block 12-Pos",
    "Programmable Logic I/O Card",
    "Acoustic Ceiling Baffle Panel",
    "Brushless Cooling Fan 120mm",
    "Fiber Optic LC-LC Duplex Trunk",
    "Surge Protection Device Type 2",
    "Pneumatic Solenoid Valve 5/2",
    "Pressure Transducer 0-100 PSI",
    "Rackmount PDU 20A Horizontal",
    "LED High-Bay Luminaire 150W",
    "Thermal Paste Cartridge 50g",
    "Heavy-Duty Cable Tray Splice",
    "Rotary Cam Disconnect Switch",
    "Digital Panel Meter True-RMS",
)

ROOM_LABELS: tuple[str, ...] = (
    "Conference Room B AV Upgrade",
    "North Annex Audio Rack",
    "West Lab Bench Retrofit",
    "Building 4 Mezzanine Panel",
    "Central Utility Chiller Tie-In",
    "South Wing Lighting Phase 2",
    "Data Closet 2B Fiber Cutover",
    "Loading Dock Gate Controls",
)

FORMULA_INJECTION_DESCRIPTIONS: tuple[str, ...] = (
    "=CMD|' /C calc'!A0 Controller Module",
    "+123-Unit Mounting Bracket Kit",
    "@SUM(A1:A5) Sensor Calibration Pack",
    "-24V DC Relay Interface Board",
    "=HYPERLINK(\"http://example.invalid\",\"Spec\") Coupler",
)

FREIGHT_LABELS: tuple[str, ...] = (
    "UPS Ground Freight",
    "FedEx Priority Shipping",
    "LTL Pallet Freight Charge",
    "Standard Shipping & Delivery",
)

NON_SHIPPING_FEE_LABELS: tuple[str, ...] = (
    "State & Local Sales Tax (8.5%)",
    "Warehouse Handling Fee",
    "Small Order Processing Charge",
    "Environmental Recycling Fee",
)


@dataclass(frozen=True)
class VendorProfile:
    """Synthetic vendor contact metadata."""

    name: str
    address: str
    city_state_zip: str
    phone: str
    email: str


@dataclass(frozen=True)
class SplitCatalog:
    """Disjoint catalog parameters for either train or test split."""

    split: str
    vendors: tuple[str, ...]
    buyers: tuple[str, ...]
    mpn_prefixes: tuple[str, ...]
    math_mpns: tuple[str, ...]
    po_start: int
    pr_start: int
    mpn_num_start: int


def get_split_catalog(split: str) -> SplitCatalog:
    """Return the strictly disjoint catalog for 'train' or 'test'."""
    if split == "train":
        return SplitCatalog(
            split="train",
            vendors=TRAIN_VENDORS,
            buyers=TRAIN_BUYERS,
            mpn_prefixes=TRAIN_MPN_PREFIXES,
            math_mpns=TRAIN_MATH_MPNS,
            po_start=400_000,
            pr_start=100,
            mpn_num_start=1000,
        )
    if split == "test":
        return SplitCatalog(
            split="test",
            vendors=TEST_VENDORS,
            buyers=TEST_BUYERS,
            mpn_prefixes=TEST_MPN_PREFIXES,
            math_mpns=TEST_MATH_MPNS,
            po_start=800_000,
            pr_start=500,
            mpn_num_start=6000,
        )
    raise ValueError(f"Unsupported split '{split}'. Expected 'train' or 'test'.")


def build_vendor_profile(vendor_name: str, fake: Faker) -> VendorProfile:
    """Generate deterministic synthetic address and contact details for a vendor."""
    slug = "".join(ch.lower() for ch in vendor_name.split()[0] if ch.isalnum()) or "vendor"
    return VendorProfile(
        name=vendor_name,
        address=fake.street_address(),
        city_state_zip=f"{fake.city()}, {fake.state_abbr()} {fake.zipcode()}",
        phone=fake.numerify("(###) 555-####"),
        email=f"quotes@{slug}-supply.example.com",
    )


def generate_mpn(catalog: SplitCatalog, rng: random.Random, *, math_like: bool = False) -> str:
    """Generate a split-disjoint Manufacturer Part Number."""
    if math_like:
        return rng.choice(catalog.math_mpns)
    prefix = rng.choice(catalog.mpn_prefixes)
    middle = rng.randint(catalog.mpn_num_start, catalog.mpn_num_start + 3999)
    suffix = rng.choice(("A", "B", "C", "R2", "PRO", "IND", "XL"))
    return f"{prefix}-{middle}-{suffix}"


def generate_pr_string(catalog: SplitCatalog, rng: random.Random) -> str:
    """Generate an explicit verbatim PR # string with optional room/job description."""
    pr_num = rng.randint(catalog.pr_start, catalog.pr_start + 399)
    sub = rng.randint(1, 4)
    style = rng.randint(0, 3)
    room = rng.choice(ROOM_LABELS)
    if style == 0:
        return f"PR-{pr_num}-{sub} - {room}"
    if style == 1:
        return f"Job {pr_num}-{sub} / {room}"
    if style == 2:
        return f"{pr_num}-{sub} ({room})"
    return f"PR-{pr_num}"
