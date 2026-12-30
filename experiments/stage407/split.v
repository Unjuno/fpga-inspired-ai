// Six independent contexts. At most one unretired job per context.
// The consumer always accepts a decision. Feedback must echo its context
// and selected arm exactly once, on a later cycle.
module split #(parameter W=20)(
    input clk,input reset,input valid,input [2:0] ctx,output ready,
    output reg grant,output reg [2:0] tag,output reg [1:0] arm,output reg probe,
    input done,input [2:0] retired,input [1:0] selected,input [W-1:0] sample);
reg [W-1:0] t0[0:5],t1[0:5],t2[0:5];
reg [3:0] phase[0:5];
reg [5:0] busy,warm;
reg [W-1:0] a,b,c;
reg [3:0] step;
reg [2:0] idx;
reg occupied;
wire [1:0] best=a<=b && a<=c ? 0 : b<=c ? 1 : 2;
assign ready=!busy[ctx];
wire [W-1:0] prior=selected==0 ? t0[retired] : selected==1 ? t1[retired] : t2[retired];
wire [W:0] total={1'b0,prior}+{1'b0,sample};
wire [W-1:0] value=warm[retired] ? total[W:1] : sample;
integer i;
always @(posedge clk) begin
    if(reset) begin
        busy<=0; warm<=0; occupied<=0; grant<=0;
        for(i=0;i<6;i=i+1) begin
            phase[i]<=0; t0[i]<=0; t1[i]<=0; t2[i]<=0;
        end
    end else begin
        occupied<=valid && ready;
        if(valid && ready) begin
            idx<=ctx; busy[ctx]<=1;
            a<=t0[ctx]; b<=t1[ctx]; c<=t2[ctx]; step<=phase[ctx];
        end
        grant<=occupied;
        if(occupied) begin
            tag<=idx; probe<=step<3;
            arm<=step<3 ? step[1:0] : best;
        end
        if(done) begin
            busy[retired]<=0;
            phase[retired]<=phase[retired]+1'b1;
            if(phase[retired]==2) warm[retired]<=1;
            case(selected)
                0: t0[retired]<=value;
                1: t1[retired]<=value;
                2: t2[retired]<=value;
            endcase
        end
    end
end
endmodule
