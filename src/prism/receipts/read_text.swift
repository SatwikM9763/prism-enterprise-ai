// Reads the text in a photo or PDF with the tools built into macOS: Vision and PDFKit.
// Usage: read_text <file>. Prints JSON: one list of text pieces for each page.
//
// x and y are the middle of a piece, measured from the top left in page widths.

import AppKit
import PDFKit
import Vision

let maxPages = 5
let longestSide = 3000

struct Piece: Encodable {
    let text: String
    let x, y, height: Double
    var second: String?  // What the second reading saw in the same place.
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data(message.utf8))
    exit(1)
}

/// Find the sheet of paper in a photo, then cut it out and straighten it, like a scanner app.
func straighten(_ image: CGImage) -> CGImage {
    let request = VNDetectDocumentSegmentationRequest()
    try? VNImageRequestHandler(cgImage: image).perform([request])
    guard let paper = request.results?.first, paper.confidence > 0.8,
        paper.boundingBox.width * paper.boundingBox.height > 0.2
    else { return image }
    let whole = CIImage(cgImage: image)
    func corner(_ point: CGPoint) -> CIVector {
        CIVector(x: point.x * whole.extent.width, y: point.y * whole.extent.height)
    }
    let flat = whole.applyingFilter("CIPerspectiveCorrection", parameters: [
        "inputTopLeft": corner(paper.topLeft), "inputTopRight": corner(paper.topRight),
        "inputBottomLeft": corner(paper.bottomLeft), "inputBottomRight": corner(paper.bottomRight),
    ])
    return CIContext().createCGImage(flat, from: flat.extent) ?? image
}

func recognise(_ image: CGImage, languages: [String]) throws -> [Piece] {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = languages
    request.usesLanguageCorrection = false  // It can "correct" names and bill numbers.
    try VNImageRequestHandler(cgImage: image).perform([request])
    let shape = Double(image.height) / Double(image.width)
    return (request.results ?? []).compactMap { found in
        guard let text = found.topCandidates(1).first?.string else { return nil }
        let box = found.boundingBox
        return Piece(
            text: text, x: box.midX, y: (1 - box.midY) * shape, height: box.height * shape)
    }
}

/// Vision does not know the rupee sign. In English it often reads it as a digit, so ₹742 becomes
/// 8742. Its Arabic reader does not make that mistake, so a second reading shows where it happened.
func readPicture(_ original: CGImage) throws -> [Piece] {
    let image = straighten(original)
    let second = try recognise(image, languages: ["ar-SA", "en-US"])
    return try recognise(image, languages: ["en-US"]).map { piece in
        var piece = piece
        piece.second = second.first {
            abs($0.y - piece.y) < piece.height / 2 && abs($0.x - piece.x) < piece.height
        }?.text
        return piece
    }
}

/// A PDF made by a computer already holds its text, so nothing has to be recognised.
func readTextLayer(_ page: PDFPage) -> [Piece] {
    let area = page.bounds(for: .mediaBox)
    guard let everything = page.selection(for: area) else { return [] }
    return everything.selectionsByLine().compactMap { line in
        let box = line.bounds(for: page)
        guard let text = line.string, !text.trimmingCharacters(in: .whitespaces).isEmpty else {
            return nil
        }
        return Piece(
            text: text, x: (box.midX - area.minX) / area.width,
            y: (area.maxY - box.midY) / area.width, height: box.height / area.width)
    }
}

func readPage(_ page: PDFPage) throws -> [Piece] {
    let pieces = readTextLayer(page)
    if !pieces.isEmpty { return pieces }
    // A scan: turn the page into a picture first.
    let area = page.bounds(for: .mediaBox)
    let scale = CGFloat(longestSide) / max(area.width, area.height)
    let size = NSSize(width: area.width * scale, height: area.height * scale)
    let picture = page.thumbnail(of: size, for: .mediaBox)
    guard let image = picture.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        return []
    }
    return try readPicture(image)
}

guard CommandLine.arguments.count == 2 else { fail("Give one file to read.") }
let url = URL(fileURLWithPath: CommandLine.arguments[1]) as CFURL

var pages: [[Piece]] = []
do {
    let start = try FileHandle(forReadingFrom: url as URL).read(upToCount: 5)
    if start == Data("%PDF-".utf8) {
        guard let pdf = PDFDocument(url: url as URL) else { fail("This PDF is damaged.") }
        if pdf.isLocked { fail("This PDF has a password. Save a copy without one first.") }
        if pdf.pageCount > maxPages { fail("This PDF has more than \(maxPages) pages.") }
        pages = try (0..<pdf.pageCount).compactMap { pdf.page(at: $0) }.map(readPage)
    } else {
        // "Transform" turns a phone photo the right way up.
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: longestSide,
        ]
        guard let source = CGImageSourceCreateWithURL(url, nil),
            let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
        else { fail("This file is not a photo or PDF that PRISM can open.") }
        pages = [try readPicture(image)]
    }
} catch {
    fail("macOS could not read the text in this file.")
}
FileHandle.standardOutput.write(try JSONEncoder().encode(pages))
