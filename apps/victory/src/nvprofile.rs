//! `VICTORY_NV_SHADER_HEAP_MB=<MiB>` (off by default; NVIDIA cards only): the
//! NVIDIA driver's shader compiler heap for this program, set in the driver's
//! application profiles before the device is made.
//!
//! The translated pipelines number in the thousands, and the driver's default
//! heap for compiling them can run out: the device is then lost with
//! `0x887A0007`. The setting (`0x001abc0f`, in bytes) is not one NVIDIA
//! documents; 1024 is the value known to work.
//!
//! What it changes stays after the run: a profile named `VIctory` in the
//! driver's settings, with this program's file name as its application (or
//! the profile that already names it), holding the one setting. NVIDIA's own
//! tools show it and can remove it.

use std::ffi::c_void;

const SETTING: u32 = 0x001a_bc0f;
const PROFILE: &str = "VIctory";

const INITIALIZE: u32 = 0x0150_e828;
const CREATE_SESSION: u32 = 0x0694_d52e;
const DESTROY_SESSION: u32 = 0xdad9_cff8;
const LOAD_SETTINGS: u32 = 0x375d_bd6b;
const SAVE_SETTINGS: u32 = 0xfcbc_7e14;
const FIND_PROFILE_BY_NAME: u32 = 0x7e4a_9a0b;
const CREATE_PROFILE: u32 = 0xcc17_6068;
const CREATE_APPLICATION: u32 = 0x4347_a9de;
const FIND_APPLICATION_BY_NAME: u32 = 0xeee5_66b2;
const SET_SETTING: u32 = 0x577d_d202;

/// `NvAPI_UnicodeString`.
type Name = [u16; 2048];

/// `NVDRS_SETTING_V1` (packed to 4 in nvapi.h; every field is 4-aligned).
#[repr(C)]
struct Setting {
    version: u32,
    name: Name,
    id: u32,
    kind: u32,
    location: u32,
    is_current_predefined: u32,
    is_predefined_valid: u32,
    /// The unions: a `u32` first, as large as `NVDRS_BINARY_SETTING`.
    predefined: [u32; 1025],
    current: [u32; 1025],
}

/// `NVDRS_PROFILE_V1`.
#[repr(C)]
struct Profile {
    version: u32,
    name: Name,
    gpu_support: u32,
    is_predefined: u32,
    apps: u32,
    settings: u32,
}

/// `NVDRS_APPLICATION_V4`.
#[repr(C)]
struct Application {
    version: u32,
    is_predefined: u32,
    app_name: Name,
    friendly_name: Name,
    launcher: Name,
    file_in_folder: Name,
    flags: u32,
    command_line: Name,
}

/// `MAKE_NVAPI_VERSION`.
const fn version<T>(ver: u32) -> u32 {
    size_of::<T>() as u32 | (ver << 16)
}

const _: () = assert!(size_of::<Setting>() == 12320 && size_of::<Profile>() == 4116 && size_of::<Application>() == 20492);

fn name(s: &str) -> Name {
    let mut out = [0u16; 2048];
    for (o, c) in out.iter_mut().zip(s.encode_utf16().take(2047)) {
        *o = c;
    }
    out
}

/// The heap asked for, in bytes: `None` when the switch is unset, 0 or not a number.
fn asked(value: Option<&str>) -> Option<u32> {
    let mb: u32 = value?.trim().parse().ok()?;
    (1..=4095).contains(&mb).then_some(mb << 20)
}

/// Sets it when asked: a line on what happened, never an error (the run goes on).
pub fn apply() {
    let Some(bytes) = asked(std::env::var("VICTORY_NV_SHADER_HEAP_MB").ok().as_deref()) else {
        return;
    };
    #[cfg(windows)]
    match set(bytes) {
        Ok(()) => println!("NVIDIA shader compiler heap: {} MiB in the driver's profile for this program.", bytes >> 20),
        Err(why) => println!("NVIDIA shader compiler heap not set: {why}."),
    }
    #[cfg(not(windows))]
    let _ = bytes;
}

#[cfg(windows)]
fn set(bytes: u32) -> Result<(), String> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *const c_void;
    }
    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x800;
    if crate::on_wine() {
        return Err("not under Wine".to_owned());
    }
    let exe = std::env::current_exe().ok().and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_lowercase()));
    let exe = exe.ok_or("this program's file name is not known")?;
    let dll: Vec<u16> = "nvapi64.dll".encode_utf16().chain([0]).collect();
    // SAFETY: NUL-terminated names; the library stays loaded (the driver loads it anyway).
    let query = unsafe {
        let module = LoadLibraryExW(dll.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
        if module.is_null() {
            return Err("no NVIDIA driver (nvapi64.dll)".to_owned());
        }
        GetProcAddress(module, c"nvapi_QueryInterface".as_ptr().cast())
    };
    if query.is_null() {
        return Err("nvapi64.dll has no nvapi_QueryInterface".to_owned());
    }
    // SAFETY: `nvapi_QueryInterface` is `void* (*)(NvU32)`.
    let query: unsafe extern "C" fn(u32) -> *const c_void = unsafe { std::mem::transmute(query) };
    let find = |id: u32, what: &str| {
        // SAFETY: takes an id, answers a function or null.
        let f = unsafe { query(id) };
        if f.is_null() { Err(format!("this driver has no {what}")) } else { Ok(f) }
    };
    let ok = |status: i32, what: &str| if status == 0 { Ok(()) } else { Err(format!("{what} answered {status}")) };

    type Handle = *mut c_void;
    // SAFETY (all the transmutes below): nvapi.h's prototypes of these ids.
    let initialize: unsafe extern "C" fn() -> i32 = unsafe { std::mem::transmute(find(INITIALIZE, "NvAPI_Initialize")?) };
    let create_session: unsafe extern "C" fn(*mut Handle) -> i32 =
        unsafe { std::mem::transmute(find(CREATE_SESSION, "DRS_CreateSession")?) };
    let destroy_session: unsafe extern "C" fn(Handle) -> i32 =
        unsafe { std::mem::transmute(find(DESTROY_SESSION, "DRS_DestroySession")?) };
    let load: unsafe extern "C" fn(Handle) -> i32 = unsafe { std::mem::transmute(find(LOAD_SETTINGS, "DRS_LoadSettings")?) };
    let save: unsafe extern "C" fn(Handle) -> i32 = unsafe { std::mem::transmute(find(SAVE_SETTINGS, "DRS_SaveSettings")?) };
    let find_profile: unsafe extern "C" fn(Handle, *const u16, *mut Handle) -> i32 =
        unsafe { std::mem::transmute(find(FIND_PROFILE_BY_NAME, "DRS_FindProfileByName")?) };
    let create_profile: unsafe extern "C" fn(Handle, *mut Profile, *mut Handle) -> i32 =
        unsafe { std::mem::transmute(find(CREATE_PROFILE, "DRS_CreateProfile")?) };
    let create_app: unsafe extern "C" fn(Handle, Handle, *mut Application) -> i32 =
        unsafe { std::mem::transmute(find(CREATE_APPLICATION, "DRS_CreateApplication")?) };
    let find_app: unsafe extern "C" fn(Handle, *const u16, *mut Handle, *mut Application) -> i32 =
        unsafe { std::mem::transmute(find(FIND_APPLICATION_BY_NAME, "DRS_FindApplicationByName")?) };
    let set_setting: unsafe extern "C" fn(Handle, Handle, *mut Setting) -> i32 =
        unsafe { std::mem::transmute(find(SET_SETTING, "DRS_SetSetting")?) };

    // SAFETY: no arguments.
    ok(unsafe { initialize() }, "NvAPI_Initialize")?;
    let mut session: Handle = std::ptr::null_mut();
    // SAFETY: a valid out pointer.
    ok(unsafe { create_session(&mut session) }, "DRS_CreateSession")?;
    let done = (|| {
        // SAFETY (the calls below): a live session; structures of the sizes
        // their versions name, zeroed but for what is set; NUL-terminated names.
        ok(unsafe { load(session) }, "DRS_LoadSettings")?;
        let exe_name = name(&exe);
        let mut profile: Handle = std::ptr::null_mut();
        // SAFETY: all-zero is a valid value of these plain structures.
        let mut app: Box<Application> = Box::new(unsafe { std::mem::zeroed() });
        app.version = version::<Application>(4);
        if unsafe { find_app(session, exe_name.as_ptr(), &mut profile, &mut *app) } != 0 || profile.is_null() {
            let profile_name = name(PROFILE);
            if unsafe { find_profile(session, profile_name.as_ptr(), &mut profile) } != 0 || profile.is_null() {
                // SAFETY: as above.
                let mut p: Box<Profile> = Box::new(unsafe { std::mem::zeroed() });
                p.version = version::<Profile>(1);
                p.name = profile_name;
                ok(unsafe { create_profile(session, &mut *p, &mut profile) }, "DRS_CreateProfile")?;
            }
            // SAFETY: as above.
            *app = unsafe { std::mem::zeroed() };
            app.version = version::<Application>(4);
            app.app_name = exe_name;
            app.friendly_name = name(PROFILE);
            ok(unsafe { create_app(session, profile, &mut *app) }, "DRS_CreateApplication")?;
        }
        // SAFETY: as above.
        let mut s: Box<Setting> = Box::new(unsafe { std::mem::zeroed() });
        s.version = version::<Setting>(1);
        s.id = SETTING;
        s.kind = 0; // NVDRS_DWORD_TYPE
        s.current[0] = bytes;
        ok(unsafe { set_setting(session, profile, &mut *s) }, "DRS_SetSetting")?;
        ok(unsafe { save(session) }, "DRS_SaveSettings")
    })();
    // SAFETY: the session made above, used by nothing after this.
    unsafe { destroy_session(session) };
    done
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_heap_is_asked_for_in_mebibytes_and_off_unless_asked() {
        assert_eq!(asked(None), None);
        assert_eq!(asked(Some("0")), None);
        assert_eq!(asked(Some("x")), None);
        assert_eq!(asked(Some("1024")), Some(0x4000_0000));
        assert_eq!(asked(Some("4096")), None);
    }

    #[test]
    fn the_structures_name_their_sizes_as_nvapi_does() {
        assert_eq!(version::<Setting>(1), 0x1_3020);
        assert_eq!(version::<Profile>(1), 0x1_1014);
        assert_eq!(version::<Application>(4), 0x4_500c);
    }
}
