// Turn an HTML file into a PDF with the Mac's own text system: swift html_to_pdf.swift in.html out.pdf
import AppKit
let a = CommandLine.arguments
let text = NSAttributedString(html: try Data(contentsOf: URL(fileURLWithPath: a[1])), documentAttributes: nil)!
let info = NSPrintInfo(dictionary: [.jobDisposition: NSPrintInfo.JobDisposition.save, .jobSavingURL: URL(fileURLWithPath: a[2])])
info.paperSize = NSSize(width: 595, height: 842)
let view = NSTextView(frame: NSRect(x: 0, y: 0, width: 595 - info.leftMargin - info.rightMargin, height: 700))
view.textStorage!.setAttributedString(text)
let job = NSPrintOperation(view: view, printInfo: info)
job.showsPrintPanel = false; job.showsProgressPanel = false
print(job.run())
