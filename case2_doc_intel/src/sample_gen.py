"""Synthetic PDF & TXT invoice sample generator for Case 2."""

import argparse
import json
from pathlib import Path
from case2_doc_intel.src.config import EVAL_SET_PATH, SAMPLES_DIR


def _escape_pdf_text(line: str) -> str:
    return line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_simple_pdf(path: Path, lines: list[str]) -> None:
    """Write a minimal valid PDF-1.4 document readable by pypdf without external deps."""
    stream_lines = ["BT", "/F1 11 Tf", "50 760 Td", "15 TL"]
    for idx, line in enumerate(lines):
        escaped = _escape_pdf_text(line)
        stream_lines.append(f"({escaped}) Tj" if idx == 0 else f"T* ({escaped}) Tj")
    stream_lines.append("ET")
    stream_bytes = "\n".join(stream_lines).encode("latin-1", errors="replace")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
        + stream_bytes
        + b"\nendstream\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    path.write_bytes(bytes(pdf))


def generate_samples(samples_dir: Path = SAMPLES_DIR, eval_set_path: Path = EVAL_SET_PATH) -> int:
    """Create synthetic PDF/TXT invoice samples, 1 corrupt PDF, and labeled eval_set.jsonl."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    eval_set_path.parent.mkdir(parents=True, exist_ok=True)

    specs = [
        {
            "doc_id": "inv_001",
            "file_name": "inv_001_clean.pdf",
            "kind": "pdf",
            "sensitivity": "standard",
            "lines": [
                "INVOICE",
                "Invoice Number: INV-2026-001",
                "Vendor: PT Nusantara Cloud",
                "Invoice Date: 2026-11-01",
                "Currency: IDR",
                "Subtotal: 1000000",
                "Tax (PPN 11%): 110000",
                "Total Amount: 1110000",
            ],
            "expected": {
                "invoice_number": "INV-2026-001",
                "vendor_name": "PT Nusantara Cloud",
                "invoice_date": "2026-11-01",
                "currency": "IDR",
                "total_amount": 1110000.0,
                "tax_amount": 110000.0,
            },
        },
        {
            "doc_id": "inv_002",
            "file_name": "inv_002_clean_usd.pdf",
            "kind": "pdf",
            "sensitivity": "standard",
            "lines": [
                "COMMERCIAL INVOICE",
                "Invoice Number: INV-US-2045",
                "Vendor Name: Acme Data Systems Inc.",
                "Invoice Date: 2026-11-04",
                "Currency: USD",
                "Tax Amount: 245.00",
                "Total Amount: 2450.00",
            ],
            "expected": {
                "invoice_number": "INV-US-2045",
                "vendor_name": "Acme Data Systems Inc.",
                "invoice_date": "2026-11-04",
                "currency": "USD",
                "total_amount": 2450.0,
                "tax_amount": 245.0,
            },
        },
        {
            "doc_id": "inv_003",
            "file_name": "inv_003_clean.txt",
            "kind": "txt",
            "sensitivity": "standard",
            "lines": [
                "BILLING STATEMENT",
                "Invoice No: INV-2026-003",
                "Vendor: CV Karya Mandiri",
                "Date: 2026-11-07",
                "Currency: IDR",
                "Tax: 500000",
                "Total: 5500000",
            ],
            "expected": {
                "invoice_number": "INV-2026-003",
                "vendor_name": "CV Karya Mandiri",
                "invoice_date": "2026-11-07",
                "currency": "IDR",
                "total_amount": 5500000.0,
                "tax_amount": 500000.0,
            },
        },
        {
            "doc_id": "inv_004",
            "file_name": "inv_004_varied_labels.pdf",
            "kind": "pdf",
            "sensitivity": "standard",
            "lines": [
                "TAX INVOICE",
                "Bill Ref #: BILL-9921",
                "Supplier: PT Solusi Analitik",
                "Issued On: 09 Nov 2026",
                "Currency: IDR",
                "VAT (11%): Rp 330,000",
                "Balance Due: Rp 3,330,000",
            ],
            "expected": {
                "invoice_number": "BILL-9921",
                "vendor_name": "PT Solusi Analitik",
                "invoice_date": "2026-11-09",
                "currency": "IDR",
                "total_amount": 3330000.0,
                "tax_amount": 330000.0,
            },
        },
        {
            "doc_id": "inv_005",
            "file_name": "inv_005_noisy_format.txt",
            "kind": "txt",
            "sensitivity": "standard",
            "lines": [
                "*** PAYMENT NOTICE ***",
                "inv_no :: INV/2026/055",
                "Vendor - PT Sinar Digital",
                "Date: 12/11/2026 (DD/MM/YYYY)",
                "Currency -> IDR",
                "Tax: 88,000 | TOTAL PAYABLE: 888,000",
            ],
            "expected": {
                "invoice_number": "INV/2026/055",
                "vendor_name": "PT Sinar Digital",
                "invoice_date": "2026-11-12",
                "currency": "IDR",
                "total_amount": 888000.0,
                "tax_amount": 88000.0,
            },
        },
        {
            "doc_id": "inv_006",
            "file_name": "inv_006_missing_date.pdf",
            "kind": "pdf",
            "sensitivity": "standard",
            "lines": [
                "DRAFT INVOICE",
                "Invoice Number: INV-2026-006",
                "Vendor: PT Mega Logistik",
                "Currency: IDR",
                "Tax: 150000",
                "Total Amount: 1650000",
            ],
            "expected": {
                "invoice_number": "INV-2026-006",
                "vendor_name": "PT Mega Logistik",
                "invoice_date": None,
                "currency": "IDR",
                "total_amount": 1650000.0,
                "tax_amount": 150000.0,
            },
        },
        {
            "doc_id": "inv_007",
            "file_name": "inv_007_incomplete.txt",
            "kind": "txt",
            "sensitivity": "standard",
            "lines": [
                "INVOICE STUB (INCOMPLETE SCAN)",
                "Invoice Number: INV-2026-007",
                "Date: 2026-11-15",
                "Currency: USD",
                "Amount: [UNREADABLE]",
            ],
            "expected": {
                "invoice_number": "INV-2026-007",
                "vendor_name": None,
                "invoice_date": "2026-11-15",
                "currency": "USD",
                "total_amount": None,
                "tax_amount": None,
            },
        },
        {
            "doc_id": "inv_008",
            "file_name": "inv_008_confidential_pii.txt",
            "kind": "txt",
            "sensitivity": "confidential",
            "lines": [
                "CONFIDENTIAL VENDOR INVOICE",
                "Invoice Number: INV-2026-008",
                "Vendor: PT Rahasia Sejahtera",
                "Invoice Date: 2026-11-18",
                "Currency: IDR",
                "Tax Amount: 220000",
                "Total Amount: 2220000",
                "Billing Contact: billing.secret@vteki-demo.test",
                "Phone: +62 812-3456-7890",
                "NPWP: 01.234.567.8-901.000",
                "Account No: 1234567890",
            ],
            "expected": {
                "invoice_number": "INV-2026-008",
                "vendor_name": "PT Rahasia Sejahtera",
                "invoice_date": "2026-11-18",
                "currency": "IDR",
                "total_amount": 2220000.0,
                "tax_amount": 220000.0,
            },
        },
    ]

    eval_lines: list[str] = []
    for item in specs:
        target = samples_dir / item["file_name"]
        if item["kind"] == "pdf":
            write_simple_pdf(target, item["lines"])
        else:
            target.write_text("\n".join(item["lines"]) + "\n", encoding="utf-8")

        eval_lines.append(
            json.dumps(
                {
                    "doc_id": item["doc_id"],
                    "file_name": item["file_name"],
                    "sensitivity": item["sensitivity"],
                    "expected": item["expected"],
                }
            )
        )

    # Also write a malformed PDF fixture for negative error-handling tests
    (samples_dir / "inv_009_corrupt.pdf").write_bytes(b"%PDF-1.4\nCORRUPT_BINARY_STREAM_WITHOUT_EOF")
    eval_set_path.write_text("\n".join(eval_lines) + "\n", encoding="utf-8")
    return len(specs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic PDF/TXT invoice samples for Case 2.")
    parser.add_argument("--samples-dir", type=Path, default=SAMPLES_DIR)
    parser.add_argument("--eval-set", type=Path, default=EVAL_SET_PATH)
    args = parser.parse_args()
    count = generate_samples(samples_dir=args.samples_dir, eval_set_path=args.eval_set)
    print(f"Generated {count} labeled samples + 1 corrupt PDF in {args.samples_dir}")


if __name__ == "__main__":
    main()
