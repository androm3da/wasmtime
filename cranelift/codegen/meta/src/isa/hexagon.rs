use crate::cdsl::isa::TargetIsa;
use crate::cdsl::settings::SettingGroupBuilder;

pub(crate) fn define() -> TargetIsa {
    let mut setting = SettingGroupBuilder::new("hexagon");

    // Hexagon V60 is the baseline for now
    let _has_v60 = setting.add_bool(
        "has_v60",
        "has Hexagon v60?",
        "Hexagon V60 processor features",
        true,
    );

    // HVX (Hexagon Vector eXtensions) support
    let _has_hvx = setting.add_bool(
        "has_hvx",
        "has HVX support?",
        "Hexagon Vector eXtensions support",
        false,
    );

    // Vector length options for HVX
    let _hvx_length = setting.add_enum(
        "hvx_length",
        "HVX vector length",
        "Length of HVX vectors in bytes",
        vec!["b64", "b128"],
    );

    // Packet size - Hexagon executes up to 4 instructions per packet
    let _packet_size = setting.add_enum(
        "packet_size",
        "Maximum instructions per packet",
        "Maximum number of instructions that can be executed in parallel",
        vec!["p1", "p2", "p3", "p4"],
    );

    TargetIsa::new("hexagon", setting.build())
}
