#pragma once

// WHO HOLDS A FILE, for an error that would otherwise only say "Access is denied".
//
// On Windows a rename over a file another process has open without delete sharing fails,
// and the error names no one. The Restart Manager answers the question the error leaves:
// which processes have the file open. A module publish that fails names them, so the next
// occurrence of a rare collision says whose handle it was instead of leaving a guess.
//
// POSIX replaces an open file by rename without complaint, so there is nothing to ask.

#include <string>

// "held by <image> (pid N), ..." for each process holding `path` open, or "" when none is
// found, the query fails, or the platform has no such question.
std::string describeFileHolders(const std::string& path);
