' Generic hidden launcher for Windows scheduled tasks.
'
' Usage (task action):
'   wscript.exe //B //Nologo "<this file>" "<full command line>"
'
' Why: powershell.exe -WindowStyle Hidden still creates and briefly shows a
' console window (~0.1-1s), so a task repeating every 2 minutes kept flashing a
' black box. wscript.exe is a GUI subsystem process, so nothing is ever shown.
Option Explicit

Dim sh, rc
If WScript.Arguments.Count = 0 Then WScript.Quit 2

Set sh = CreateObject("WScript.Shell")
rc = sh.Run(WScript.Arguments(0), 0, True)
WScript.Quit rc
