"""Regenerates the three sample papers: digital PDF, scanned PDF, phone photo. Needs reportlab."""
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

here = Path(__file__).parent
L = [("c", "MODEL EXAMINATION, DECEMBER 2026"), ("c", "COMPUTER NETWORKS AND SECURITY"),
     ("l", "Time: 2 Hours", "Max. Marks: 40"), ("c", ""), ("l", "Instructions:"),
     ("l", "1. Answer all questions in Part A."), ("l", "2. Write neatly and number your answers."), ("c", ""),
     ("c", "PART A"), ("c", "(Answer all questions. Each question carries 3 marks)"),
     ("l", "1. Which layer of the OSI model is responsible for routing packets?"),
     ("i", "(a) Physical        (b) Transport"), ("i", "(c) Network        (d) Session"),
     ("l", "2. What is the size of the UDP header?"),
     ("l", "3. What is phishing?"),
     ("l", "4. State the boiling point of liquid nitrogen."), ("c", ""), ("c", "PART B"),
     ("l", "5. a) Explain how TCP establishes a connection using the three-way", ""),
     ("i", "handshake.", "(7)"),
     ("i", "b) Why is UDP called an unreliable protocol? Mention two of its uses.", "(7)"),
     ("c", "OR"), ("l", "6. Compare symmetric and asymmetric encryption with one example of", ""),
     ("i", "each.", "(14)"), ("c", "*****")]
c = canvas.Canvas(str(here / "paper.pdf"), pagesize=A4, invariant=1)
y = 780
for kind, text, *right in L:
    c.setFont("Times-Roman", 12.5)
    if kind == "c":
        c.drawCentredString(297, y, text)
    else:
        c.drawString(60 if kind == "l" else 85, y, text)
    if right:
        c.drawRightString(540, y, right[0])
    y -= 25
c.save()
subprocess.run(["pdftoppm", "-r", "200", "-gray", "-png", "-singlefile", here / "paper.pdf", "/tmp/pp"], check=True)
g = cv2.imread("/tmp/pp.png", 0)
rng = np.random.default_rng(1)
noise = lambda im, s: np.clip(im + rng.normal(0, s, im.shape), 0, 255).astype(np.uint8)
h, w = g.shape
scan = cv2.warpAffine(g, cv2.getRotationMatrix2D((w / 2, h / 2), 1.6, 1), (w, h), borderValue=255)
Image.fromarray(noise(cv2.GaussianBlur(scan, (3, 3), 0), 8)).save(here / "paper_scan.pdf", resolution=200)
W, H = 2000, 2700
quad = np.float32([[210, 190], [1800, 130], [1880, 2540], [130, 2480]])
m = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), quad)
photo = cv2.warpPerspective(g, m, (W, H), borderValue=60).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W]
photo *= 0.95 - 0.45 * np.clip((xx / W + yy / H - 0.7), 0, 1)     # shadow across the lower right
photo = noise(cv2.GaussianBlur(photo, (5, 5), 0), 7)
Image.fromarray(photo).convert("RGB").save(here / "paper_photo.jpg", quality=80)
