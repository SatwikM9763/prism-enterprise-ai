// Draws the made-up sample receipts listed in receipts.jsonl.
// Run from the project folder: swift data/receipts/make_samples.swift
// "pdf" is a normal PDF, "photo" looks like a phone picture, "scan" is a picture inside a PDF.

import AppKit
import CoreImage

let folder = URL(fileURLWithPath: "data/receipts")
let width: CGFloat = 420, margin: CGFloat = 28, lineHeight: CGFloat = 24

func draw(_ lines: [[String]], font name: String, height: CGFloat) {
    NSColor.white.setFill()
    NSRect(x: 0, y: 0, width: width, height: height).fill()
    let font = NSFont(name: name, size: 14)!
    let style: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: NSColor.black]
    var y = height - margin - lineHeight
    for line in lines {
        // One text is centred. Two or more are spread from the left edge to the right edge.
        for (index, text) in line.enumerated() where !text.isEmpty {
            let size = text.size(withAttributes: style)
            let share = line.count == 1 ? 0.5 : CGFloat(index) / CGFloat(line.count - 1)
            let x = margin + (width - 2 * margin - size.width) * share
            text.draw(at: NSPoint(x: x, y: y), withAttributes: style)
        }
        y -= lineHeight
    }
}

func picture(_ lines: [[String]], font: String, height: CGFloat) -> CIImage {
    let scale: CGFloat = 2.5
    let bitmap = NSBitmapImageRep(
        bitmapDataPlanes: nil, pixelsWide: Int(width * scale), pixelsHigh: Int(height * scale),
        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
        colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    bitmap.size = NSSize(width: width, height: height)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)
    draw(lines, font: font, height: height)
    NSGraphicsContext.restoreGraphicsState()
    return CIImage(bitmapImageRep: bitmap)!
}

/// Tilt the paper, put it on a brown table, add a shadow across it and blur it slightly.
func photograph(_ paper: CIImage, tilt: CGFloat, blur: CGFloat) -> CIImage {
    let w = paper.extent.width, h = paper.extent.height
    let frame = CGRect(x: -140, y: -140, width: w + 280, height: h + 280)
    let tilted = paper
        .applyingFilter("CIPerspectiveTransform", parameters: [
            "inputTopLeft": CIVector(x: w * 0.03, y: h), "inputTopRight": CIVector(x: w * 0.97, y: h),
            "inputBottomLeft": CIVector(x: 0, y: 0), "inputBottomRight": CIVector(x: w, y: 0),
        ])
        .transformed(by: CGAffineTransform(translationX: -w / 2, y: -h / 2)
            .concatenating(CGAffineTransform(rotationAngle: tilt * .pi / 180))
            .concatenating(CGAffineTransform(translationX: w / 2, y: h / 2)))
    let table = CIImage(color: CIColor(red: 0.42, green: 0.29, blue: 0.19)).cropped(to: frame)
    let shadow = CIFilter(name: "CILinearGradient", parameters: [
        "inputPoint0": CIVector(x: 0, y: 0), "inputPoint1": CIVector(x: w, y: h),
        "inputColor0": CIColor(red: 0, green: 0, blue: 0, alpha: 0.4),
        "inputColor1": CIColor(red: 0, green: 0, blue: 0, alpha: 0),
    ])!.outputImage!.cropped(to: frame)
    return shadow.composited(over: tilted.composited(over: table)).clampedToExtent()
        .applyingGaussianBlur(sigma: blur).cropped(to: frame)
        .transformed(by: CGAffineTransform(translationX: 140, y: 140))
}

func writePDF(to url: URL, height: CGFloat, _ content: () -> Void) {
    var page = CGRect(x: 0, y: 0, width: width, height: height)
    let context = CGContext(url as CFURL, mediaBox: &page, nil)!
    context.beginPDFPage(nil)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(cgContext: context, flipped: false)
    content()
    NSGraphicsContext.restoreGraphicsState()
    context.endPDFPage()
    context.closePDF()
}

let records = try String(contentsOf: folder.appendingPathComponent("receipts.jsonl"), encoding: .utf8)
for record in records.split(separator: "\n") {
    let sample = try JSONSerialization.jsonObject(with: Data(record.utf8)) as! [String: Any]
    let lines = sample["lines"] as! [[String]]
    let font = sample["font"] as! String
    let url = folder.appendingPathComponent(sample["file"] as! String)
    let height = CGFloat(lines.count) * lineHeight + 2 * margin
    if sample["look"] as! String == "pdf" {
        writePDF(to: url, height: height) { draw(lines, font: font, height: height) }
        continue
    }
    let photo = photograph(
        picture(lines, font: font, height: height),
        tilt: sample["tilt"] as! CGFloat, blur: sample["blur"] as! CGFloat)
    let image = CIContext().createCGImage(photo, from: photo.extent)!
    if sample["look"] as! String == "scan" {
        writePDF(to: url, height: height) {
            NSGraphicsContext.current!.cgContext.draw(
                image, in: CGRect(x: 0, y: 0, width: width, height: height))
        }
    } else {
        let jpeg = NSBitmapImageRep(cgImage: image)
            .representation(using: .jpeg, properties: [.compressionFactor: 0.7])!
        try jpeg.write(to: url)
    }
}
