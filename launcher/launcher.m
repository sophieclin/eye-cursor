// Tiny native launcher for EyeCursor.app.
// Asks macOS for camera access *as this app* (so the permission prompt appears and
// EyeCursor shows up in Privacy & Security > Camera), then runs start.sh, which
// launches the Python script. Child processes inherit this app's permissions.
#import <AVFoundation/AVFoundation.h>
#import <Foundation/Foundation.h>
#import <spawn.h>
#import <sys/wait.h>

extern char **environ;

int main(int argc, char *argv[]) {
    @autoreleasepool {
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block BOOL granted = NO;
        [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo
                                 completionHandler:^(BOOL ok) {
            granted = ok;
            dispatch_semaphore_signal(sem);
        }];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        if (!granted) {
            fprintf(stderr, "Camera access denied. Enable EyeCursor in System Settings > "
                            "Privacy & Security > Camera.\n");
            FILE *f = fopen("/tmp/eye_cursor.log", "w");
            if (f) {
                fputs("Camera access denied. Enable EyeCursor in System Settings > "
                      "Privacy & Security > Camera, then relaunch.\n", f);
                fclose(f);
            }
            return 1;
        }

        NSString *dir = [[[NSBundle mainBundle] executablePath] stringByDeletingLastPathComponent];
        NSString *script = [dir stringByAppendingPathComponent:@"start.sh"];
        char *args[] = {"/bin/bash", (char *)[script fileSystemRepresentation], NULL};
        pid_t pid;
        if (posix_spawn(&pid, "/bin/bash", NULL, NULL, args, environ) != 0) return 2;
        int status = 0;
        waitpid(pid, &status, 0);
        return WIFEXITED(status) ? WEXITSTATUS(status) : 3;
    }
}
