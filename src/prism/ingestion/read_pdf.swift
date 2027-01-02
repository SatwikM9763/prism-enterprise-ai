// Reads the text stored in a PDF with PDFKit, which is built into macOS.
// Usage: read_pdf <file>. Prints JSON: one list of text pieces for each page.
//
// x and end are the left and right edge of a piece and y is its middle, measured from the top left as a share of
// the page. Size is in points. Pictures of text are not read: see pdf.py for the reason.

import AppKit
import PDFKit

let maxPages = 100

struct Piece: Encodable {
    let text: String
    let x, end, y, height, size: Double
    let bold: Bool
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data(message.utf8))
    exit(1)
}

/// The size of most letters in a line, and whether all of them are bold.
func look(_ line: PDFSelection) -> (size: Double, bold: Bool) {
    guard let text = line.attributedString else { return (0, false) }
    var letters: [Double: Int] = [:]
    var bold = true
    text.enumerateAttribute(.font, in: NSRange(location: 0, length: text.length)) { value, range, _ in
        let part = (text.string as NSString).substring(with: range)
        let count = part.filter { !$0.isWhitespace }.count
        guard count > 0, let font = value as? NSFont else { return }
        let size = (Double(font.pointSize) * 2).rounded() / 2
        letters[size, default: 0] += count
        let name = font.fontName.lowercased()
        bold = bold && (font.fontDescriptor.symbolicTraits.contains(.bold)
            || ["bold", "black", "heavy"].contains { name.contains($0) })
    }
    guard let size = letters.max(by: { ($0.value, $0.key) < ($1.value, $1.key) })?.key else {
        return (0, false)
    }
    return (size, bold)
}

func readPage(_ page: PDFPage) -> [Piece] {
    let area = page.bounds(for: .cropBox)
    // Choosing the text by area would drop a letter that touches the edge of the page.
    let all = NSRange(location: 0, length: page.numberOfCharacters)
    guard let everything = page.selection(for: all) else { return [] }
    return everything.selectionsByLine().compactMap { line in
        guard let text = line.string, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else { return nil }
        let box = line.bounds(for: page)
        let (size, bold) = look(line)
        return Piece(
            text: text, x: (box.minX - area.minX) / area.width,
            end: (box.maxX - area.minX) / area.width,
            y: (area.maxY - box.midY) / area.height, height: box.height / area.height,
            size: size, bold: bold)
    }
}

guard CommandLine.arguments.count == 2 else { fail("Give one file to read.") }
let url = URL(fileURLWithPath: CommandLine.arguments[1])
let start = try? FileHandle(forReadingFrom: url).read(upToCount: 5)
guard start == Data("%PDF-".utf8) else { fail("This file is not a PDF.") }
guard let pdf = PDFDocument(url: url) else { fail("This PDF is damaged.") }
if pdf.isLocked { fail("This PDF has a password. Save a copy without one first.") }
if pdf.pageCount > maxPages { fail("This PDF has more than \(maxPages) pages.") }
let pages = (0..<pdf.pageCount).compactMap { pdf.page(at: $0) }.map(readPage)
FileHandle.standardOutput.write(try JSONEncoder().encode(pages))
