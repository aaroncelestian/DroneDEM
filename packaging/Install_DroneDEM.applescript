on run
	set installerPath to POSIX path of (path to me)
	set installerFolder to do shell script "dirname " & quoted form of installerPath
	set bootstrap to installerFolder & "/Install DroneDEM.command"
	tell application "Terminal"
		activate
		do script "zsh " & quoted form of bootstrap
	end tell
end run
