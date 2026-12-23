#define MyAppName "AlphaCut"
#define MyAppPublisher "SysAdminDoc"
#define MyAppURL "https://github.com/SysAdminDoc/AlphaCut"

#ifndef AppVersion
#define AppVersion "1.6.14"
#endif

#ifndef SourceExe
#define SourceExe "..\..\dist\AlphaCut-windows.exe"
#endif

#ifndef OutputDir
#define OutputDir "..\..\dist\installer"
#endif

[Setup]
AppId={{0CB97942-95F9-4FB8-A3CF-38244DDA2651}
AppName={#MyAppName}
AppVersion={#AppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
AppUpdatesURL={#MyAppURL}/releases
VersionInfoProductName={#MyAppName}
VersionInfoVersion={#AppVersion}
VersionInfoProductTextVersion={#AppVersion}
DefaultDirName={localappdata}\Programs\AlphaCut
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
LicenseFile=..\..\docs\distribution\NOTICE.txt
OutputDir={#OutputDir}
OutputBaseFilename=AlphaCut-Setup-{#AppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest
UninstallDisplayIcon={app}\AlphaCut.exe
SetupIconFile=..\..\assets\brand\alphacut.ico
#ifdef InstallerSignTool
SignTool={#InstallerSignTool}
SignedUninstaller=yes
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked
Name: "updatecheck"; Description: "Ask GitHub for a new version each time AlphaCut starts (nothing about you or your files is sent)"; GroupDescription: "Network access:"

[Files]
Source: "{#SourceExe}"; DestDir: "{app}"; DestName: "AlphaCut.exe"; Flags: ignoreversion
Source: "..\..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\models.json"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\docs\*"; DestDir: "{app}\docs"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\..\assets\brand\*"; DestDir: "{app}\assets\brand"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\AlphaCut"; Filename: "{app}\AlphaCut.exe"
Name: "{group}\Uninstall AlphaCut"; Filename: "{uninstallexe}"
Name: "{autodesktop}\AlphaCut"; Filename: "{app}\AlphaCut.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\AlphaCut.exe"; Description: "Launch AlphaCut"; Flags: nowait postinstall skipifsilent

[Code]
{ Leaving the network task unticked turns the startup check off in the app's own settings file.
  Ticking it changes nothing, so a choice made in the app survives an upgrade. }
procedure CurStepChanged(CurStep: TSetupStep);
var
  Folder, Path: String;
  Text: AnsiString;
  Settings: String;
begin
  if (CurStep <> ssPostInstall) or WizardIsTaskSelected('updatecheck') then
    Exit;
  Folder := ExpandConstant('{%USERPROFILE}\.alphacut');
  Path := Folder + '\settings.json';
  Settings := '{}';
  if LoadStringFromFile(Path, Text) and (Pos('{', String(Text)) > 0) then
    Settings := String(Text);
  if Pos('"check_updates": true', Settings) > 0 then
    StringChangeEx(Settings, '"check_updates": true', '"check_updates": false', True)
  else if Pos('"check_updates"', Settings) = 0 then
  begin
    if Trim(Settings) = '{}' then
      Settings := '{"check_updates": false}'
    else
      Insert('"check_updates": false, ', Settings, Pos('{', Settings) + 1);
  end;
  ForceDirectories(Folder);
  SaveStringToFile(Path, AnsiString(Settings), False);
end;
