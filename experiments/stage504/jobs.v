// One slot per four-beat group. Responses carry {slot,term}.
module windowed #(parameter D=16, POLICY=2, W=$clog2(D), N=D/4)(
    input clk,input reset,input [1:0] req,input [9:0] id0,id1,output [1:0] grant,
    output request,input accept,output [11:0] address,output [W-1:0] ticket,
    input response,input [W-1:0] returned,input [31:0] din,
    output result,output reg [9:0] tag,output [59:0] sums);
reg [N-1:0] live;
reg [N-1:0] older[0:N-1];
reg [D-1:0] filled;
reg [31:0] data[0:D-1];
reg [9:0] ids[0:N-1];
reg writing;
reg [W-3:0] wr,rd;
reg [1:0] send_term,term;
wire issue;
wire [9:0] job;
wire service=!writing && !(&live);
dispatch queue(clk,reset,req,id0,id1,service,grant,issue,job);
assign address={ids[wr],send_term};
assign ticket={wr,send_term};
assign request=writing && !reset;
wire push=request && accept;
wire [N-1:0] complete;
genvar g;
generate for(g=0;g<N;g=g+1) begin: status
    assign complete[g]=live[g] && (&filled[4*g +: 4]);
end endgenerate
reg [W-3:0] vacant,oldest,prepared;
integer i,j;
always @* begin
    vacant=0; oldest=0; prepared=0;
    for(i=N-1;i>=0;i=i-1) begin
        if(!live[i]) vacant=i;
        if(live[i] && !(|(older[i] & live))) oldest=i;
        if(complete[i] && !(|(older[i] & complete))) prepared=i;
    end
end
wire pick_full=(POLICY>=2) && (|complete);
wire [W-3:0] selected=term!=0 ? rd : (pick_full ? prepared : oldest);
wire [W-1:0] index={selected,term};
wire valid=live[selected] && filled[index] &&
           (term!=0 || POLICY==0 || POLICY==3 || complete[selected]);
wire ready;
wire pop=valid && ready;
wire [31:0] unused;
head engine(clk,reset,valid,term==0,term==3,data[index],ready,unused,result,sums);
always @(posedge clk) begin
    if(reset) begin
        live<=0; filled<=0; wr<=0; rd<=0; writing<=0;
        send_term<=0; term<=0; tag<=0;
        for(j=0;j<N;j=j+1) older[j]<=0;
    end else begin
        if(issue) begin
            live[vacant]<=1;
            ids[vacant]<=job;
            wr<=vacant; writing<=1;
            older[vacant]<=live;
        end
        if(push) begin
            send_term<=send_term+1;
            if(send_term==3) writing<=0;
        end
        if(response) begin data[returned]<=din; filled[returned]<=1; end
        if(pop) begin
            filled[index]<=0;
            term<=term+1;
            rd<=selected;
            if(term==3) begin
                tag<=ids[selected];
                live[selected]<=0;
                for(j=0;j<N;j=j+1) older[j][selected]<=0;
            end
        end
    end
end
endmodule
