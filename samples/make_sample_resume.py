"""Builds samples/sample_resume.pdf. Everything in it is made up."""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

TEXT = """Maya Fernwood
maya.fernwood@example.com | +1 555 010 0199 | github.com/maya-fernwood-example

SUMMARY
Data analyst who turns messy sales and support data into clear reports.

SKILLS
Python, SQL, pandas, PostgreSQL, Tableau, Excel, Git

EXPERIENCE
Data Analyst, Bluepeak Outdoor Ltd, 2022 - 2025
- Built 12 Tableau dashboards used by the sales and support teams
- Cut weekly report time from 6 hours to 2 hours with Python scripts
- Wrote SQL checks that found duplicate orders in PostgreSQL
Junior Analyst, Larkfield Books, 2020 - 2022
- Cleaned survey data from 3,000 customers in Excel and pandas
- Helped move monthly reports from Excel to SQL

EDUCATION
BSc Statistics, Eastmere University, 2020

PROJECTS
Bike share explorer: a small Python app that maps public bike trips
"""


def main() -> None:
    out = Path(__file__).with_name("sample_resume.pdf")
    c = canvas.Canvas(str(out), pagesize=A4, invariant=1)
    c.setTitle("Made-up sample resume")
    y = 790
    for line in TEXT.splitlines():
        c.setFont("Helvetica-Bold" if line.isupper() else "Helvetica", 10.5)
        c.drawString(56, y, line)
        y -= 17
    c.save()


if __name__ == "__main__":
    main()
