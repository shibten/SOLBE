import XCTest
import Photos
@testable import SpektrafilmCore

final class PhotoSaveTests: XCTestCase {
    func testDenied() {
        XCTAssertThrowsError(try ImageExporter.checkPermission(.denied))
    }

    func testMainFailure() async throws { try await retry(failing: .jpeg) }
    func testDepthFailure() async throws { try await retry(failing: .png16) }

    private func retry(failing: ExportFormat) async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        var pending = PendingPhotoSave(data: Data([1]), format: .jpeg, depth: Data([2]), url: url)
        defer { pending.discard() }
        let files = try XCTUnwrap(pending.shareItems as? [URL])
        XCTAssertEqual(try files.map { try Data(contentsOf: $0) }, [Data([1]), Data([2])])
        do {
            try await pending.save { _, format in
                if format == failing { throw CocoaError(.fileWriteUnknown) }
            }
            XCTFail()
        } catch CocoaError.fileWriteUnknown {}
        XCTAssertEqual(pending.photoSaved, failing == .png16)
        XCTAssertEqual(pending.shareItems.count, failing == .jpeg ? 2 : 1)
        try await pending.save { data, format in
            if failing == .png16 { XCTAssertEqual(format, .png16) }
            XCTAssertEqual(data, Data([format == .jpeg ? 1 : 2]))
        }
        XCTAssertFalse(files.contains { FileManager.default.fileExists(atPath: $0.path) })
    }
}
