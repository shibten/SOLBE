import SwiftUI
import SpektrafilmCore

extension EditorViewModel {
    private static var presetDirectory: URL {
        URL.applicationSupportDirectory.appending(path: "Presets", directoryHint: .isDirectory)
    }

    private static func presetURL(_ id: UUID) -> URL {
        presetDirectory.appending(path: id.uuidString + ".json")
    }

    private static func writePreset(_ preset: LookPreset) throws {
        try FileManager.default.createDirectory(at: presetDirectory, withIntermediateDirectories: true)
        try JSONEncoder().encode(preset).write(to: presetURL(preset.id), options: .atomic)
    }

    func loadPresets() {
        let key = "didInstallDuskPreset"
        if !UserDefaults.standard.bool(forKey: key) {
            do {
                if !FileManager.default.fileExists(atPath: Self.presetURL(LookPreset.dusk.id).path) {
                    try Self.writePreset(.dusk)
                }
                UserDefaults.standard.set(true, forKey: key)
            } catch {
                errorMessage = Self.userMessage(for: error)
            }
        }
        let files = try? FileManager.default.contentsOfDirectory(at: Self.presetDirectory, includingPropertiesForKeys: nil)
        let loaded = (files ?? []).compactMap { url -> LookPreset? in
            guard url.pathExtension == "json",
                  let data = try? Data(contentsOf: url),
                  let preset = try? JSONDecoder().decode(LookPreset.self, from: data),
                  preset.version == 1,
                  url.lastPathComponent == Self.presetURL(preset.id).lastPathComponent,
                  !preset.name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  let film = ProfileRepository.shared.profileIfPresent(named: preset.look.film), film.isFilming,
                  let print = ProfileRepository.shared.profileIfPresent(named: preset.look.print), print.isPrinting,
                  (try? preset.look.apply(to: RuntimePhotoParams(film: film, print: print), film: film, print: print)) != nil
            else { return nil }
            return preset.replacingLook(with: preset.look.currentOptions)
        }
        savedPresets = LookPreset.ordered(loaded, ids: UserDefaults.standard.stringArray(forKey: "presetOrder") ?? [])
        saveOrder()
    }

    private func saveOrder() {
        UserDefaults.standard.set(savedPresets.map { $0.id.uuidString }, forKey: "presetOrder")
    }

    func movePresets(from offsets: IndexSet, to destination: Int) {
        savedPresets.move(fromOffsets: offsets, toOffset: destination)
        saveOrder()
    }

    func currentLook(includeRAW: Bool = true) throws -> PhotoLook {
        let raw = includeRAW ? RAWLook(proRAWParams, autoExposure: params.camera.autoExposure, initialFilmEV: initialFilmEV) : nil
        return try PhotoLook.capture(params, raw: raw)
    }

    func savePreset(name: String, includeRAW: Bool) {
        let name = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !bypassFilmSimulation, !name.isEmpty, !savedPresets.contains(where: { $0.hasName(name) }) else { return }
        do {
            try store(LookPreset(name: name, look: currentLook(includeRAW: includeRAW)))
        } catch {
            errorMessage = Self.userMessage(for: error)
        }
    }

    func renamePreset(_ preset: LookPreset, name: String) {
        var updated = preset
        updated.name = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !updated.name.isEmpty, savedPresets.contains(preset),
              !savedPresets.contains(where: { $0.id != preset.id && $0.hasName(name) }) else { return }
        do {
            try store(updated, select: false)
        } catch {
            errorMessage = Self.userMessage(for: error)
        }
    }

    func overwritePreset(_ preset: LookPreset, includeRAW: Bool) {
        guard !bypassFilmSimulation, savedPresets.contains(preset) else { return }
        do {
            try store(preset.replacingLook(with: currentLook(includeRAW: includeRAW)))
        } catch {
            errorMessage = Self.userMessage(for: error)
        }
    }

    private func store(_ preset: LookPreset, select: Bool = true) throws {
        try Self.writePreset(preset)
        if select { presetSelection.saved(preset.id) }
        if let index = savedPresets.firstIndex(where: { $0.id == preset.id }) {
            savedPresets[index] = preset
        } else {
            savedPresets.append(preset)
            saveOrder()
        }
    }

    func deletePreset(_ preset: LookPreset) {
        guard savedPresets.contains(preset) else { return }
        do {
            try FileManager.default.removeItem(at: Self.presetURL(preset.id))
            savedPresets.removeAll { $0.id == preset.id }
            presetSelection.deleted(preset.id)
            saveOrder()
        } catch {
            errorMessage = Self.userMessage(for: error)
        }
    }

    var selectedPreset: LookPreset? {
        savedPresets.first { $0.id == presetSelection.id }
    }

    func checkPresetSelection() {
        guard presetSelection.id != nil, let preset = selectedPreset else { return }
        guard !bypassFilmSimulation, let current = try? currentLook(includeRAW: preset.look.raw != nil),
              preset.look.matches(current, isRAW: sourceKind.isRAW) else {
            presetSelection = PresetSelection()
            return
        }
    }

    func applyPreset(_ preset: LookPreset) {
        do {
            var next = presetSelection
            let before = PresetSelection.Original(look: try currentLook(includeRAW: false), bypass: bypassFilmSimulation,
                                                  raw: proRAWParams, auto: params.camera.autoExposure)
            next.select(preset.id, before: before)
            if next.id != nil {
                let raw = preset.look.raw?.apply(to: proRAWParams, initialFilmEV: initialFilmEV, isRAW: sourceKind.isRAW)
                try applyLook(preset.look, bypass: false, raw: raw ?? proRAWParams,
                              auto: preset.look.raw?.autoExposure ?? params.camera.autoExposure)
            } else if let original = presetSelection.original {
                var raw = original.raw
                raw.decoderVersion = proRAWParams.decoderVersion
                try applyLook(original.look, bypass: original.bypass, raw: raw, auto: original.auto)
            } else {
                try applyLook(PhotoLook.capture(Self.makeDefaultParams()), bypass: false,
                              raw: proRAWParams, auto: params.camera.autoExposure)
            }
            presetSelection = next
        } catch {
            errorMessage = Self.userMessage(for: error)
        }
    }

    private func applyLook(_ look: PhotoLook, bypass: Bool, raw: ProRAWDecodeParams, auto: Bool) throws {
        var updated = try look.apply(to: params, film: ProfileRepository.shared.profile(named: look.film),
                                     print: ProfileRepository.shared.profile(named: look.print))
        updated.camera.autoExposure = auto
        let needsDecode = (bypass != bypassFilmSimulation && bypassChangesRAWDecode)
            || (activeSource != nil && proRAWParams != raw)
        suppressReactiveUpdates = true
        bypassFilmSimulation = bypass
        params = updated
        proRAWParams = raw
        suppressReactiveUpdates = false
        clearExportEstimateCache()
        if needsDecode {
            renderTask?.cancel()
            scheduleRAWDecodeAndSimulate(immediate: true)
        } else {
            scheduleSimulation(immediate: true)
        }
    }
}
