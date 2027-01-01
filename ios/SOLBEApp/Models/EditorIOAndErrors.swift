import CoreTransferable
import Foundation
import SpektrafilmCore
import UniformTypeIdentifiers

enum SourceImageKind: Equatable, Sendable {
    case sample
    case standard
    case bayerRAW
    case appleProRAW

    var isRAW: Bool {
        self == .bayerRAW || self == .appleProRAW
    }
}

internal typealias ActiveImageSource = ProRAWDecoder.Source

/// App-level errors with localized, user-facing descriptions.
enum EditorError: Error, LocalizedError {
    case sampleChartMissing
    case photoDataUnavailable
    case noImageLoaded
    case exportAlreadyRunning
    case exportInterruptedByBackground

    var errorDescription: String? {
        switch self {
        case .sampleChartMissing:
            return String(localized: "Could not generate the test chart.")
        case .photoDataUnavailable:
            return String(localized: "Unable to load selected photo data.")
        case .noImageLoaded:
            return String(localized: "No image is loaded.")
        case .exportAlreadyRunning:
            return String(localized: "An export is already in progress.")
        case .exportInterruptedByBackground:
            return String(localized: "Export was interrupted because SOLBE went to the background. Keep the app open while exporting, then try again.")
        }
    }
}

internal struct ExportRenderOutput: Sendable {
    let data: Data
    let width: Int
    let height: Int
    /// 16-bit grayscale inverse-depth PNG (white = near) when the depth map export option is on.
    var depthMapPNG: Data? = nil
    var decoder: String? = nil
}

internal struct DNGFileTransferable: Transferable {
    let fileURL: URL

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(importedContentType: UTType("com.adobe.raw-image") ?? .rawImage) { received in
            let ext = received.file.pathExtension.isEmpty ? "dng" : received.file.pathExtension
            let dest = ImportStagingStore.makeStagingURL(extension: ext)
            try FileManager.default.copyItem(at: received.file, to: dest)
            ImportStagingStore.markFresh(dest)
            return DNGFileTransferable(fileURL: dest)
        }
    }
}

internal struct RawImageFileTransferable: Transferable {
    let fileURL: URL

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(importedContentType: .rawImage) { received in
            let ext = received.file.pathExtension.isEmpty ? "raw" : received.file.pathExtension
            let dest = ImportStagingStore.makeStagingURL(extension: ext)
            try FileManager.default.copyItem(at: received.file, to: dest)
            ImportStagingStore.markFresh(dest)
            return RawImageFileTransferable(fileURL: dest)
        }
    }
}
